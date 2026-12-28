package approval

import (
	"errors"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/tool"
)

// BeforeTool はリスクに応じて、実行、承認依頼、拒否を振り分ける。停止中はリスクによらず止める。
//
// 承認済みかどうかは Session の State ではなく Service で確かめる。
// 返す結果はモデルが読むので、承認依頼の ID と待っている理由を入れる。
func BeforeTool(s *Service) llmagent.BeforeToolCallback {
	return func(ctx agent.Context, t tool.Tool, args map[string]any) (map[string]any, error) {
		out, err := s.beforeTool(ctx.UserID(), t.Name(), args)
		if h, ok := errors.AsType[*Halt](err); ok {
			return map[string]any{
				"status":  "halted",
				"reason":  h.Reason,
				"message": "操作は止められている。この依頼は実行も登録もしていない。再開の後に頼み直す",
			}, nil
		}
		return out, err
	}
}

func (s *Service) beforeTool(user, name string, args map[string]any) (map[string]any, error) {
	risk := s.Assess(name, args)
	switch risk {
	case Low:
		return nil, s.checkHalt(user, name)
	case Forbidden:
		return map[string]any{"status": "forbidden", "message": "この操作は承認があっても実行できない"}, s.checkHalt(user, name)
	case Medium, High:
	}
	ok, err := s.Consume(user, name, args)
	if ok || err != nil {
		return nil, err
	}
	r, err := s.Open(user, name, args, risk)
	if err != nil {
		return nil, err
	}
	who := "依頼者本人の確認"
	if risk == High {
		who = "承認者の承認"
	}
	return map[string]any{
		"status":     "pending_approval",
		"request_id": r.ID,
		"risk":       risk.String(),
		"message":    who + "を待っている。承認されたら同じ内容でもう一度依頼する",
	}, nil
}

func (s *Service) checkHalt(user, name string) error {
	s.lock()
	defer s.mu.Unlock()
	if h := s.refuseLocked("", user, name); h != nil {
		return h
	}
	return nil
}
