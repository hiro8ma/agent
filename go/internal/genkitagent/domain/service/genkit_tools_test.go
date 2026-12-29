package service

import (
	"context"
	"testing"

	"github.com/hiro8ma/agent/go/internal/genkitagent/domain/externalservice"
	"github.com/hiro8ma/agent/go/internal/genkitagent/domain/model"
)

type fixedGate struct {
	externalservice.ActionGate
	decision model.ActionDecision
}

func (g fixedGate) Authorize(context.Context, string, map[string]any) (*model.ActionDecision, error) {
	return &g.decision, nil
}

// unshippedOrders は UpdatePaymentMethod を持たず、実行に進んだら panic で落ちる。
type unshippedOrders struct{ externalservice.OrderService }

func (unshippedOrders) GetOrder(_ context.Context, orderID string) (*model.Order, error) {
	return &model.Order{ID: orderID}, nil
}

func TestRequestPaymentChangeDoesNotExecute(t *testing.T) {
	t.Parallel()
	testCases := map[string]struct {
		decision   model.ActionDecision
		wantStatus any
		wantReason any
		wantErr    bool
	}{
		"停止中は理由を返す":     {decision: model.ActionDecision{Outcome: model.ActionHalted, HaltReason: "調査"}, wantStatus: "halted", wantReason: "調査"},
		"知らない判定はエラーにする": {decision: model.ActionDecision{Outcome: "unknown"}, wantErr: true},
		"空の判定はエラーにする":   {decision: model.ActionDecision{}, wantErr: true},
	}
	for tn, tc := range testCases {
		t.Run(tn, func(t *testing.T) {
			t.Parallel()
			out, err := requestPaymentChange(t.Context(), fixedGate{decision: tc.decision}, unshippedOrders{}, "ord-001", "クレジットカード")
			if (err != nil) != tc.wantErr {
				t.Fatalf("err = %v, 結果 = %v", err, out)
			}
			if out["status"] != tc.wantStatus || out["reason"] != tc.wantReason {
				t.Errorf("結果 = %v", out)
			}
		})
	}
}
