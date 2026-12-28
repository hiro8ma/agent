package adapter_test

import (
	"net/http"
	"net/http/httptest"
	"slices"
	"testing"
	"time"

	"connectrpc.com/connect"

	actionv1 "github.com/hiro8ma/agent/go/gen/action/v1"
	"github.com/hiro8ma/agent/go/gen/action/v1/actionv1connect"
	"github.com/hiro8ma/agent/go/internal/action/adapter"
	"github.com/hiro8ma/agent/go/internal/approval"
	"github.com/hiro8ma/agent/go/internal/lib/libconnect"
)

const (
	toolLow       = "add_note"
	toolHigh      = "change_payment"
	toolForbidden = "delete_all"
)

func rules() map[string]approval.Rule {
	return map[string]approval.Rule{
		toolHigh:      func(map[string]any) approval.Risk { return approval.High },
		toolForbidden: func(map[string]any) approval.Risk { return approval.Forbidden },
	}
}

func newClient(t *testing.T, svc *approval.Service) actionv1connect.ActionServiceClient {
	t.Helper()
	mux := http.NewServeMux()
	mux.Handle(adapter.NewHandler(svc, libconnect.HeaderAuthenticator))
	srv := httptest.NewTestServer(t, mux)
	return actionv1connect.NewActionServiceClient(srv.Client(), srv.URL)
}

func as[T any](user string, msg *T) *connect.Request[T] {
	req := connect.NewRequest(msg)
	req.Header().Set(libconnect.UserHeader, user)
	return req
}

func authorize(t *testing.T, c actionv1connect.ActionServiceClient, user, tool string) *actionv1.AuthorizeResponse {
	t.Helper()
	res, err := c.Authorize(t.Context(), as(user, &actionv1.AuthorizeRequest{Tool: tool}))
	if err != nil {
		t.Fatalf("Authorize(%s) error = %v", tool, err)
	}
	return res.Msg
}

func TestListAuditWithoutRequest(t *testing.T) {
	t.Parallel()
	c := newClient(t, approval.NewService(rules(), []string{"manager"}, time.Hour))
	for _, tool := range []string{toolLow, toolHigh, toolForbidden} {
		authorize(t, c, "alice", tool)
	}

	testCases := map[string]struct {
		user     string
		view     actionv1.AuditView
		want     []string
		wantCode connect.Code
	}{
		"承認者は自動の許可と拒否を読める":        {user: "manager", view: actionv1.AuditView_AUDIT_VIEW_NO_REQUEST, want: []string{"auto_allow alice " + toolLow, "forbidden alice " + toolForbidden}},
		"依頼者は自分の記録でも読めない":         {user: "alice", view: actionv1.AuditView_AUDIT_VIEW_NO_REQUEST, wantCode: connect.CodePermissionDenied},
		"view が無く番号も空なら承認者にも返さない": {user: "manager", wantCode: connect.CodeNotFound},
		"view が無く番号も空なら依頼者にも返さない": {user: "alice", wantCode: connect.CodeNotFound},
	}
	for tn, tc := range testCases {
		t.Run(tn, func(t *testing.T) {
			t.Parallel()
			res, err := c.ListAudit(t.Context(), as(tc.user, &actionv1.ListAuditRequest{View: tc.view}))
			if tc.wantCode != 0 {
				if connect.CodeOf(err) != tc.wantCode {
					t.Errorf("code = %v, want %v", connect.CodeOf(err), tc.wantCode)
				}
				return
			}
			if err != nil {
				t.Fatalf("ListAudit() error = %v", err)
			}
			var got []string
			for _, e := range res.Msg.GetEntries() {
				got = append(got, e.GetAction()+" "+e.GetActor()+" "+e.GetDetail())
			}
			if !slices.Equal(got, tc.want) {
				t.Errorf("記録 = %v, want %v", got, tc.want)
			}
		})
	}
}
