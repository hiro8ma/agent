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

func TestHaltPermissions(t *testing.T) {
	t.Parallel()
	testCases := map[string]struct {
		user       string
		wantHalt   connect.Code
		wantResume connect.Code
	}{
		"承認者は止めて戻せる":           {user: "manager"},
		"止める役は止められるが戻せない":      {user: "oncall", wantResume: connect.CodePermissionDenied},
		"依頼者は止められず戻せない":        {user: "alice", wantHalt: connect.CodePermissionDenied, wantResume: connect.CodePermissionDenied},
		"利用者が分からなければ止められず戻せない": {user: "", wantHalt: connect.CodeUnauthenticated, wantResume: connect.CodeUnauthenticated},
	}
	for tn, tc := range testCases {
		t.Run(tn, func(t *testing.T) {
			t.Parallel()
			c := newClient(t, approval.NewService(rules(), []string{"manager"}, time.Hour).WithBrake([]string{"oncall"}, ""))
			check := func(op string, err error, want connect.Code) {
				t.Helper()
				if (err == nil) != (want == 0) || (err != nil && connect.CodeOf(err) != want) {
					t.Errorf("%s の結果 = %v, want code %v", op, err, want)
				}
			}
			halted := func() bool {
				t.Helper()
				res, err := c.GetHaltStatus(t.Context(), as("alice", &actionv1.GetHaltStatusRequest{}))
				if err != nil {
					t.Fatal(err)
				}
				return res.Msg.GetStatus().GetHalted()
			}

			_, err := c.Halt(t.Context(), as(tc.user, &actionv1.HaltRequest{Reason: "調査"}))
			check("Halt", err, tc.wantHalt)
			if got, want := halted(), tc.wantHalt == 0; got != want {
				t.Fatalf("Halt の後の停止 = %v, want %v", got, want)
			}

			if _, err := c.Halt(t.Context(), as("manager", &actionv1.HaltRequest{Reason: "調査"})); err != nil {
				t.Fatal(err)
			}
			_, err = c.Resume(t.Context(), as(tc.user, &actionv1.ResumeRequest{Reason: "直した"}))
			check("Resume", err, tc.wantResume)
			if got, want := halted(), tc.wantResume != 0; got != want {
				t.Errorf("Resume の後の停止 = %v, want %v", got, want)
			}
		})
	}
}

func TestHaltedAuthorizeOverRPC(t *testing.T) {
	t.Parallel()
	c := newClient(t, approval.NewService(rules(), []string{"manager"}, time.Hour))
	if _, err := c.Halt(t.Context(), as("manager", &actionv1.HaltRequest{Reason: "調査"})); err != nil {
		t.Fatal(err)
	}
	got := authorize(t, c, "alice", toolLow)
	if got.GetOutcome() != actionv1.Outcome_OUTCOME_HALTED || got.GetHaltReason() != "調査" || got.GetRequest() != nil {
		t.Errorf("停止中の判定 = %v", got)
	}
	res, err := c.GetHaltStatus(t.Context(), as("alice", &actionv1.GetHaltStatusRequest{}))
	if err != nil {
		t.Fatal(err)
	}
	if st := res.Msg.GetStatus(); st.GetActor() != "manager" || st.GetReason() != "調査" || !st.GetHaltTime().IsValid() {
		t.Errorf("停止の状態 = %v", st)
	}
}
