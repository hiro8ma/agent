package actionexec_test

import (
	"context"
	"strings"
	"testing"
	"time"

	"connectrpc.com/connect"

	actionv1 "github.com/hiro8ma/agent/go/gen/action/v1"
	"github.com/hiro8ma/agent/go/internal/action"
	"github.com/hiro8ma/agent/go/internal/agentcore/actionexec"
	"github.com/hiro8ma/agent/go/internal/agentcore/backend"
	"github.com/hiro8ma/agent/go/internal/approval"
	"github.com/hiro8ma/agent/go/internal/lib/identity"
)

type fixedGate struct{ decision approval.Decision }

func (g fixedGate) Authorize(context.Context, string, map[string]any) (approval.Decision, error) {
	return g.decision, nil
}

func (fixedGate) Take(context.Context, string) (approval.Request, error) {
	return approval.Request{}, approval.ErrNotFound
}

func TestUnknownOutcomeIsNotExecuted(t *testing.T) {
	t.Parallel()
	orders := backend.NewInMemoryOrders()
	gate := fixedGate{decision: approval.Decision{Outcome: "unknown"}}
	out, err := actionexec.RequestPaymentChange(t.Context(), gate, orders, "ord-001", "クレジットカード")
	if err == nil {
		t.Errorf("知らない判定がエラーにならない: %v", out)
	}
	if o, _ := orders.GetOrder(t.Context(), "ord-001"); o.PaymentMethod != "銀行振込" {
		t.Errorf("知らない判定で支払い方法が変わった: %s", o.PaymentMethod)
	}
}

func TestHaltedChangeIsReturnedToTheModel(t *testing.T) {
	t.Parallel()
	testCases := map[string]struct {
		gate func(t *testing.T) action.Gate
	}{
		"プロセス内の窓口": {gate: func(t *testing.T) action.Gate {
			svc := approval.NewService(action.DefaultRules(), []string{"manager"}, time.Hour)
			if err := svc.Halt("manager", "誤った変更の調査"); err != nil {
				t.Fatal(err)
			}
			return action.Local{Service: svc}
		}},
		"別プロセスの窓口": {gate: func(t *testing.T) action.Gate {
			e := newEnv(t)
			if _, err := e.actions.Halt(t.Context(), as("manager", &actionv1.HaltRequest{Reason: "誤った変更の調査"})); err != nil {
				t.Fatal(err)
			}
			return e.gate
		}},
	}
	for tn, tc := range testCases {
		t.Run(tn, func(t *testing.T) {
			t.Parallel()
			orders := backend.NewInMemoryOrders()
			ctx := identity.With(t.Context(), "alice")
			out, err := actionexec.RequestPaymentChange(ctx, tc.gate(t), orders, "ord-001", "クレジットカード")
			if err != nil {
				t.Fatalf("RequestPaymentChange() error = %v", err)
			}
			if out["status"] != "halted" || out["reason"] != "誤った変更の調査" {
				t.Errorf("停止中のツールの結果 = %v", out)
			}
			if _, ok := actionexec.PendingFromResult(action.ToolUpdatePaymentMethod, out); ok {
				t.Error("停止中の結果が承認待ちとして拾われた")
			}
			if o, _ := orders.GetOrder(ctx, "ord-001"); o.PaymentMethod != "銀行振込" {
				t.Errorf("停止中に支払い方法が変わった: %s", o.PaymentMethod)
			}
		})
	}
}

func TestApprovedChangeIsNotExecutedDuringHalt(t *testing.T) {
	t.Parallel()
	e := newEnv(t)
	id := e.requestChange(t, "クレジットカード")
	if _, err := e.actions.Decide(t.Context(), as("manager", &actionv1.DecideRequest{RequestId: id, Approve: true})); err != nil {
		t.Fatal(err)
	}
	if _, err := e.actions.Halt(t.Context(), as("manager", &actionv1.HaltRequest{Reason: "誤った変更の調査"})); err != nil {
		t.Fatal(err)
	}
	_, err := e.execute(t, "alice", id)
	if connect.CodeOf(err) != connect.CodeFailedPrecondition || !strings.Contains(err.Error(), "誤った変更の調査") {
		t.Errorf("停止中の実行 err = %v", err)
	}
	if o, _ := e.orders.GetOrder(t.Context(), "ord-001"); o.PaymentMethod != "銀行振込" {
		t.Errorf("停止中に支払い方法が変わった: %s", o.PaymentMethod)
	}
}
