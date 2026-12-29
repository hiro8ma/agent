package inmemory

import (
	"context"
	"log/slog"
	"strings"
	"testing"
	"time"

	"connectrpc.com/connect"
	"github.com/firebase/genkit/go/genkit"

	agentv1 "github.com/hiro8ma/agent/go/gen/agent/v1"
	"github.com/hiro8ma/agent/go/internal/action"
	"github.com/hiro8ma/agent/go/internal/approval"
	"github.com/hiro8ma/agent/go/internal/genkitagent/adapter/handler/connecthandler"
	"github.com/hiro8ma/agent/go/internal/genkitagent/adapter/infrastructure/actiongate"
	"github.com/hiro8ma/agent/go/internal/genkitagent/domain/model"
	"github.com/hiro8ma/agent/go/internal/genkitagent/domain/service"
	"github.com/hiro8ma/agent/go/internal/genkitagent/usecase"
	"github.com/hiro8ma/agent/go/internal/lib/identity"
)

func setShipped(s *Orders, orderID string, shipped bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	o := s.orders[orderID]
	o.Shipped = shipped
	s.orders[orderID] = o
}

// callChangeTool はモデルと同じ口から、支払い方法の変更のツールを呼ぶ。
func callChangeTool(ctx context.Context, t *testing.T, gate *actiongate.Gate, orders *Orders, orderID string) map[string]any {
	t.Helper()
	g := genkit.Init(ctx)
	service.DefineOperationsTools(g, orders, NewGeo(), gate)
	res, err := genkit.LookupTool(g, model.ToolUpdatePaymentMethod).RunRaw(ctx, map[string]any{"orderId": orderID, "paymentMethod": "クレジットカード"})
	if err != nil {
		t.Fatalf("RunRaw() error = %v", err)
	}
	out, ok := res.(map[string]any)
	if !ok {
		t.Fatalf("ツールの結果 = %T", res)
	}
	return out
}

func TestApprovedChangeIsRefusedAfterShipping(t *testing.T) {
	t.Parallel()
	svc := approval.NewService(action.DefaultRules(), []string{"manager"}, time.Hour)
	gate := actiongate.New(action.Local{Service: svc})
	orders := NewOrders()
	h := connecthandler.New(usecase.NewAgentService(service.NewRegistry(), NewSessions(), gate, orders, slog.New(slog.DiscardHandler)))
	ctx := identity.With(t.Context(), "alice")

	out := callChangeTool(ctx, t, gate, orders, "ord-001")
	id, _ := out["request_id"].(string)
	if out["status"] != model.ActionStatusPending || id == "" {
		t.Fatalf("承認待ちにならない: %v", out)
	}
	if err := svc.Decide("manager", id, true); err != nil {
		t.Fatal(err)
	}

	// 出荷を取り消しても、断られた承認は使用済みのまま残る。
	for _, step := range []struct {
		name    string
		shipped bool
		wantMsg string
	}{
		{name: "出荷の後の実行", shipped: true, wantMsg: "出荷済み"},
		{name: "出荷を取り消した後の再実行", shipped: false, wantMsg: approval.ErrNotApproved.Error()},
	} {
		setShipped(orders, "ord-001", step.shipped)
		_, err := h.ExecuteConfirmedToolCall(ctx, connect.NewRequest(&agentv1.ExecuteConfirmedToolCallRequest{ToolCallId: id}))
		if connect.CodeOf(err) != connect.CodeFailedPrecondition || !strings.Contains(err.Error(), step.wantMsg) {
			t.Errorf("%s err = %v, want FailedPrecondition と %q", step.name, err, step.wantMsg)
		}
		if o, _ := orders.GetOrder(ctx, "ord-001"); o.PaymentMethod != "銀行振込" {
			t.Errorf("%sで支払い方法が変わった: %s", step.name, o.PaymentMethod)
		}
	}

	if again := callChangeTool(ctx, t, gate, orders, "ord-001"); again["status"] != model.ActionStatusPending || again["request_id"] == id {
		t.Errorf("頼み直しが新しい承認待ちにならない: %v", again)
	}
}

func TestChangeIsRefusedBeforeApproval(t *testing.T) {
	t.Parallel()
	testCases := map[string]struct {
		orderID    string
		wantStatus any
		wantErr    bool
	}{
		"出荷済みの注文は状態を返す": {orderID: "ord-003", wantStatus: "already_shipped"},
		"無い注文はエラーを返す":   {orderID: "ord-404", wantErr: true},
	}
	for tn, tc := range testCases {
		t.Run(tn, func(t *testing.T) {
			t.Parallel()
			svc := approval.NewService(action.DefaultRules(), []string{"manager"}, time.Hour)
			ctx := identity.With(t.Context(), "alice")
			out := callChangeTool(ctx, t, actiongate.New(action.Local{Service: svc}), NewOrders(), tc.orderID)
			if (out["error"] != nil) != tc.wantErr || out["status"] != tc.wantStatus {
				t.Errorf("結果 = %v", out)
			}
			if got := svc.List("alice", approval.Mine); len(got) != 0 {
				t.Errorf("承認の依頼が作られた: %+v", got)
			}
		})
	}
}
