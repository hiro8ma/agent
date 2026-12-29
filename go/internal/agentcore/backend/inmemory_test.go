package backend

import (
	"log/slog"
	"strings"
	"testing"
	"time"

	"connectrpc.com/connect"

	agentv1 "github.com/hiro8ma/agent/go/gen/agent/v1"
	"github.com/hiro8ma/agent/go/internal/action"
	"github.com/hiro8ma/agent/go/internal/agentcore"
	"github.com/hiro8ma/agent/go/internal/agentcore/actionexec"
	"github.com/hiro8ma/agent/go/internal/approval"
	"github.com/hiro8ma/agent/go/internal/lib/identity"
)

func setShipped(s *InMemoryOrders, orderID string, shipped bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	o := s.orders[orderID]
	o.Shipped = shipped
	s.orders[orderID] = o
}

func TestApprovedChangeIsRefusedAfterShipping(t *testing.T) {
	t.Parallel()
	svc := approval.NewService(action.DefaultRules(), []string{"manager"}, time.Hour)
	gate := action.Local{Service: svc}
	orders := NewInMemoryOrders()
	h := agentcore.NewHandler(agentcore.NewRegistry(), nil, actionexec.Executor{Gate: gate, Orders: orders}, slog.New(slog.DiscardHandler))
	ctx := identity.With(t.Context(), "alice")

	out, err := actionexec.RequestPaymentChange(ctx, gate, orders, "ord-001", "クレジットカード")
	if err != nil {
		t.Fatalf("RequestPaymentChange() error = %v", err)
	}
	p, ok := actionexec.PendingFromResult(action.ToolUpdatePaymentMethod, out)
	if !ok {
		t.Fatalf("承認待ちにならない: %v", out)
	}
	if err := svc.Decide("manager", p.ID, true); err != nil {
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
		_, err := h.ExecuteConfirmedToolCall(ctx, connect.NewRequest(&agentv1.ExecuteConfirmedToolCallRequest{ToolCallId: p.ID}))
		if connect.CodeOf(err) != connect.CodeFailedPrecondition || !strings.Contains(err.Error(), step.wantMsg) {
			t.Errorf("%s err = %v, want FailedPrecondition と %q", step.name, err, step.wantMsg)
		}
		if o, _ := orders.GetOrder(ctx, "ord-001"); o.PaymentMethod != "銀行振込" {
			t.Errorf("%sで支払い方法が変わった: %s", step.name, o.PaymentMethod)
		}
	}

	out, err = actionexec.RequestPaymentChange(ctx, gate, orders, "ord-001", "クレジットカード")
	if err != nil {
		t.Fatalf("頼み直し error = %v", err)
	}
	if again, ok := actionexec.PendingFromResult(action.ToolUpdatePaymentMethod, out); !ok || again.ID == p.ID {
		t.Errorf("頼み直しが新しい承認待ちにならない: %v", out)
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
		"無い注文はエラーにする":   {orderID: "ord-404", wantErr: true},
	}
	for tn, tc := range testCases {
		t.Run(tn, func(t *testing.T) {
			t.Parallel()
			svc := approval.NewService(action.DefaultRules(), []string{"manager"}, time.Hour)
			ctx := identity.With(t.Context(), "alice")
			out, err := actionexec.RequestPaymentChange(ctx, action.Local{Service: svc}, NewInMemoryOrders(), tc.orderID, "クレジットカード")
			if (err != nil) != tc.wantErr || out["status"] != tc.wantStatus {
				t.Errorf("結果 = %v, err = %v", out, err)
			}
			if got := svc.List("alice", approval.Mine); len(got) != 0 {
				t.Errorf("承認の依頼が作られた: %+v", got)
			}
		})
	}
}
