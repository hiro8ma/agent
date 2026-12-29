// Package actionexec は承認の窓口（internal/action）を、agentcore の型で使えるようにする。ADK 版のツールと agentcore のハンドラーが使う。
package actionexec

import (
	"context"
	"errors"
	"fmt"

	"github.com/hiro8ma/agent/go/internal/action"
	"github.com/hiro8ma/agent/go/internal/agentcore"
	"github.com/hiro8ma/agent/go/internal/approval"
	"github.com/hiro8ma/agent/go/internal/lib/liberrors"
)

// RequestPaymentChange は支払い方法の変更を依頼する。ADK と Genkit のツールはこれを呼ぶ。
// 結果はモデルが読むので、承認待ちなら依頼の ID と、何を待っているかを入れる。
func RequestPaymentChange(ctx context.Context, gate action.Gate, orders agentcore.OrderService, orderID, method string) (map[string]any, error) {
	if orderID == "" || method == "" {
		return map[string]any{"status": "error", "message": "orderId と paymentMethod が要る"}, nil
	}
	// 承認者の手間を省くだけの確認。承認を待つ間にも出荷されるので、更新の側の確認は省けない。
	order, err := orders.GetOrder(ctx, orderID)
	if err != nil {
		return nil, err
	}
	if order.Shipped {
		return map[string]any{
			"status":  "already_shipped",
			"message": "出荷済みの注文の支払い方法は変えられない。この依頼は実行も登録もしていない",
		}, nil
	}
	args := map[string]any{"orderId": orderID, "paymentMethod": method}
	d, err := gate.Authorize(ctx, action.ToolUpdatePaymentMethod, args)
	if err != nil {
		return nil, err
	}
	switch d.Outcome {
	case approval.Allow:
		order, err := orders.UpdatePaymentMethod(ctx, orderID, method)
		if err != nil {
			return nil, err
		}
		return map[string]any{"status": "done", "order": order}, nil
	case approval.Deny:
		return map[string]any{"status": "forbidden", "message": "この操作は承認があっても実行できない"}, nil
	case approval.Halted:
		return map[string]any{
			"status":  "halted",
			"reason":  d.HaltReason,
			"message": "変更の操作は止められている。この依頼は実行も登録もしていない。再開の後に頼み直す",
		}, nil
	case approval.NeedsApproval:
		return map[string]any{
			"status":     StatusPending,
			"request_id": d.Request.ID,
			"risk":       d.Risk.String(),
			"input":      args,
			"message":    "承認者の承認を待っている。承認されたら依頼者が実行する",
		}, nil
	}
	return nil, fmt.Errorf("actionexec: 知らない判定 %q のため実行しない", d.Outcome)
}

// StatusPending はツールの結果で承認待ちを表す。
const StatusPending = "pending_approval"

// PendingFromResult はツールの結果が承認待ちなら、ChatResult に載せる承認待ちに写す。
// ADK と Genkit のどちらも、ツールの結果からこれで拾う。
func PendingFromResult(tool string, out map[string]any) (agentcore.PendingToolCall, bool) {
	if out["status"] != StatusPending {
		return agentcore.PendingToolCall{}, false
	}
	id, _ := out["request_id"].(string)
	input, _ := out["input"].(map[string]any)
	return agentcore.PendingToolCall{ID: id, Name: tool, Input: input}, id != ""
}

// Executor は承認済みの依頼を、承認された引数で実行する。agentcore.ToolExecutor を満たす。
type Executor struct {
	Gate   action.Gate
	Orders agentcore.OrderService
}

var _ agentcore.ToolExecutor = Executor{}

func (e Executor) Execute(ctx context.Context, id string) (map[string]any, error) {
	r, err := e.Gate.Take(ctx, id)
	if err != nil {
		if liberrors.Convert(err).Code == liberrors.CodeNotFound {
			return nil, errors.Join(agentcore.ErrPendingNotFound, err)
		}
		return nil, err
	}
	switch r.Tool {
	case action.ToolUpdatePaymentMethod:
		orderID, _ := r.Args["orderId"].(string)
		method, _ := r.Args["paymentMethod"].(string)
		order, err := e.Orders.UpdatePaymentMethod(ctx, orderID, method)
		if err != nil {
			return nil, err
		}
		return map[string]any{"order": order}, nil
	}
	return nil, fmt.Errorf("actionexec: 実行の手順が無いツール %q", r.Tool)
}
