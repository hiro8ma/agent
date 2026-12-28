package approval_test

import (
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/hiro8ma/agent/go/internal/approval"
)

const transfer = "transfer_funds"

func amount(v float64) map[string]any { return map[string]any{"amount": v, "to": "999-0001"} }

func newBrakeService(file string) *approval.Service {
	return approval.NewService(rules, []string{"manager"}, time.Hour).WithBrake([]string{"oncall"}, file)
}

func mustAuthorize(t *testing.T, svc *approval.Service, v float64) approval.Decision {
	t.Helper()
	d, err := svc.Authorize("alice", transfer, amount(v))
	if err != nil {
		t.Fatalf("Authorize() error = %v", err)
	}
	return d
}

func TestHaltRefusesEveryRisk(t *testing.T) {
	t.Parallel()
	testCases := map[string]struct {
		amount float64
		before approval.Outcome
	}{
		"低リスクの自動の許可も止める":      {amount: 50_000, before: approval.Allow},
		"中リスクは依頼を作らない":        {amount: 300_000, before: approval.NeedsApproval},
		"高リスクは依頼を作らない":        {amount: 1_500_000, before: approval.NeedsApproval},
		"承認があっても通さない操作も停止と返す": {amount: 200_000_000, before: approval.Deny},
	}
	for tn, tc := range testCases {
		t.Run(tn, func(t *testing.T) {
			t.Parallel()
			if d := mustAuthorize(t, newBrakeService(""), tc.amount); d.Outcome != tc.before {
				t.Fatalf("停止の前の判定 = %q, want %q", d.Outcome, tc.before)
			}

			svc := newBrakeService("")
			if err := svc.Halt("manager", "誤送金の調査"); err != nil {
				t.Fatalf("Halt() error = %v", err)
			}
			if d := mustAuthorize(t, svc, tc.amount); d.Outcome != approval.Halted || d.HaltReason != "誤送金の調査" {
				t.Errorf("停止中の判定 = %+v", d)
			}
			if _, err := svc.Open("alice", transfer, amount(tc.amount), approval.High); !errors.Is(err, approval.ErrHalted) {
				t.Errorf("停止中の Open() err = %v", err)
			}
			if got := svc.List("alice", approval.Mine); len(got) != 0 {
				t.Errorf("停止中に依頼ができた: %+v", got)
			}
		})
	}
}

// 止め方と実行の口のどの組でも、停止の前の承認が再開の後に残らないことを見る。
func TestApprovalBeforeHaltMustBeGivenAgain(t *testing.T) {
	t.Parallel()
	stops := map[string]func(*approval.Service, string) error{
		"RPC で止める": func(svc *approval.Service, _ string) error { return svc.Halt("oncall", "調査") },
		"ファイルを置いて止める": func(_ *approval.Service, file string) error {
			return os.WriteFile(file, nil, 0o600)
		},
	}
	executes := map[string]func(*approval.Service, string) (bool, error){
		"Take": func(svc *approval.Service, id string) (bool, error) {
			_, err := svc.Take("alice", id)
			if errors.Is(err, approval.ErrNotApproved) {
				return false, nil
			}
			return err == nil, err
		},
		"Consume": func(svc *approval.Service, _ string) (bool, error) {
			return svc.Consume("alice", transfer, amount(1_500_000))
		},
	}
	for sn, stop := range stops {
		for en, execute := range executes {
			t.Run(sn+"/"+en, func(t *testing.T) {
				t.Parallel()
				file := filepath.Join(t.TempDir(), "halt")
				svc := newBrakeService(file)
				id := mustAuthorize(t, svc, 1_500_000).Request.ID
				if err := svc.Decide("manager", id, true); err != nil {
					t.Fatal(err)
				}

				if err := stop(svc, file); err != nil {
					t.Fatal(err)
				}
				if ok, err := execute(svc, id); ok || !errors.Is(err, approval.ErrHalted) {
					t.Errorf("停止中の実行 = %v, %v", ok, err)
				}
				if r, _ := svc.Get(id); r.Status != approval.Pending || r.Approver != "" {
					t.Errorf("停止の後の依頼 = %s（承認者 %q）", r.Status, r.Approver)
				}
				if err := svc.Decide("manager", id, true); !errors.Is(err, approval.ErrHalted) {
					t.Errorf("停止中の承認 err = %v", err)
				}

				if err := svc.Resume("manager", "原因を直した"); err != nil {
					t.Fatalf("Resume() error = %v", err)
				}
				if ok, err := execute(svc, id); ok || err != nil {
					t.Errorf("承認し直す前の実行 = %v, %v", ok, err)
				}
				if err := svc.Decide("manager", id, true); err != nil {
					t.Fatalf("再開の後の承認 err = %v", err)
				}
				if ok, err := execute(svc, id); !ok || err != nil {
					t.Errorf("承認し直した後の実行 = %v, %v", ok, err)
				}
			})
		}
	}
}

func TestRejectWorksDuringHalt(t *testing.T) {
	t.Parallel()
	svc := newBrakeService("")
	id := mustAuthorize(t, svc, 1_500_000).Request.ID
	if err := svc.Decide("manager", id, true); err != nil {
		t.Fatal(err)
	}
	if err := svc.Halt("manager", "この送金が怪しい"); err != nil {
		t.Fatal(err)
	}
	if err := svc.Decide("manager", id, false); err != nil {
		t.Errorf("停止中の却下 err = %v", err)
	}
	if r, _ := svc.Get(id); r.Status != approval.Rejected {
		t.Errorf("依頼 = %s, want rejected", r.Status)
	}
}

func TestHaltFileStates(t *testing.T) {
	t.Parallel()
	testCases := map[string]struct {
		prepare    func(t *testing.T, dir string) string
		wantActor  string
		wantReason string
	}{
		"ファイルが無ければ動く": {
			prepare: func(_ *testing.T, dir string) string { return filepath.Join(dir, "halt") },
		},
		"空のファイルでも止まる": {
			prepare:   func(t *testing.T, dir string) string { return writeFile(t, dir, "") },
			wantActor: approval.HaltFileActor, wantReason: "停止のファイルが置かれている",
		},
		"文を書いたファイルは理由として読む": {
			prepare:   func(t *testing.T, dir string) string { return writeFile(t, dir, "在庫が壊れている\n") },
			wantActor: approval.HaltFileActor, wantReason: "在庫が壊れている",
		},
		"UTF-8 でない中身でも止まり、理由は文字列として返せる": {
			prepare:   func(t *testing.T, dir string) string { return writeFile(t, dir, "\xff\xfe停止") },
			wantActor: approval.HaltFileActor, wantReason: "停止",
		},
		"有無を確かめられなければ止まる": {
			prepare: func(t *testing.T, dir string) string {
				path := filepath.Join(writeFile(t, dir, ""), "halt")
				if _, err := os.Lstat(path); err == nil || errors.Is(err, fs.ErrNotExist) {
					t.Fatalf("前提が違う: Lstat() err = %v", err)
				}
				return path
			},
			wantActor: approval.HaltFileActor, wantReason: "停止のファイルの有無を確かめられない",
		},
	}
	for tn, tc := range testCases {
		t.Run(tn, func(t *testing.T) {
			t.Parallel()
			svc := newBrakeService(tc.prepare(t, t.TempDir()))
			d := mustAuthorize(t, svc, 50_000)
			h := svc.HaltStatus()
			if tc.wantReason == "" {
				if d.Outcome != approval.Allow || h != nil {
					t.Errorf("判定 = %+v, 停止 = %+v", d, h)
				}
				return
			}
			if d.Outcome != approval.Halted || d.HaltReason != tc.wantReason {
				t.Errorf("判定 = %+v, want 停止（%s）", d, tc.wantReason)
			}
			if h == nil || h.Actor != tc.wantActor || h.Reason != tc.wantReason || h.At.IsZero() {
				t.Errorf("停止 = %+v", h)
			}
		})
	}
}

func writeFile(t *testing.T, dir, content string) string {
	t.Helper()
	path := filepath.Join(dir, "halt")
	if err := os.WriteFile(path, []byte(content), 0o600); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestHaltSurvivesRestart(t *testing.T) {
	t.Parallel()
	file := filepath.Join(t.TempDir(), "halt")
	first := newBrakeService(file)
	if err := first.Halt("oncall", "誤送金の調査"); err != nil {
		t.Fatalf("Halt() error = %v", err)
	}
	want := first.HaltStatus()

	restarted := newBrakeService(file)
	if d := mustAuthorize(t, restarted, 50_000); d.Outcome != approval.Halted {
		t.Errorf("作り直した後の判定 = %+v", d)
	}
	got := restarted.HaltStatus()
	if got == nil || want == nil || got.Actor != "oncall" || got.Reason != want.Reason || !got.At.Equal(want.At) {
		t.Fatalf("作り直した後の停止 = %+v, want %+v", got, want)
	}

	if err := restarted.Resume("manager", "直した"); err != nil {
		t.Fatalf("Resume() error = %v", err)
	}
	if d := mustAuthorize(t, newBrakeService(file), 50_000); d.Outcome != approval.Allow {
		t.Errorf("再開した後に作り直した判定 = %+v", d)
	}
}

// ファイルを書けない、消せないときに、動いている側へ倒れないことを見る。
func TestHaltFileFailureStaysHalted(t *testing.T) {
	t.Parallel()
	testCases := map[string]struct {
		path    func(t *testing.T, dir string) string
		operate func(*approval.Service) error
	}{
		"ファイルに残せなくても、このプロセスでは止まる": {
			path:    func(_ *testing.T, dir string) string { return filepath.Join(dir, "missing", "halt") },
			operate: func(svc *approval.Service) error { return svc.Halt("oncall", "調査") },
		},
		"ファイルを消せなければ、再開しない": {
			path:    func(t *testing.T, dir string) string { return filepath.Join(writeFile(t, dir, ""), "halt") },
			operate: func(svc *approval.Service) error { return svc.Resume("manager", "直した") },
		},
	}
	for tn, tc := range testCases {
		t.Run(tn, func(t *testing.T) {
			t.Parallel()
			svc := newBrakeService(tc.path(t, t.TempDir()))
			if err := tc.operate(svc); !errors.Is(err, approval.ErrHaltFile) {
				t.Errorf("err = %v, want ErrHaltFile", err)
			}
			if d := mustAuthorize(t, svc, 50_000); d.Outcome != approval.Halted {
				t.Errorf("判定 = %+v, want 停止", d)
			}
		})
	}
}

func TestHaltIsAudited(t *testing.T) {
	t.Parallel()
	file := filepath.Join(t.TempDir(), "halt")
	svc := newBrakeService(file)
	id := mustAuthorize(t, svc, 1_500_000).Request.ID
	if err := svc.Decide("manager", id, true); err != nil {
		t.Fatal(err)
	}
	if err := svc.Halt("oncall", "調査"); err != nil {
		t.Fatal(err)
	}
	mustAuthorize(t, svc, 50_000)
	_, _ = svc.Take("alice", id)
	_ = svc.Resume("oncall", "もう平気")
	if err := svc.Resume("manager", "直した"); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(file, []byte("手で止めた"), 0o600); err != nil {
		t.Fatal(err)
	}
	mustAuthorize(t, svc, 50_000)
	if err := os.Remove(file); err != nil {
		t.Fatal(err)
	}
	mustAuthorize(t, svc, 50_000)

	lines := func(entries []approval.AuditEntry, err error) []string {
		if err != nil {
			t.Fatal(err)
		}
		var out []string
		for _, e := range entries {
			if e.At.IsZero() {
				t.Errorf("時刻が無い: %+v", e)
			}
			out = append(out, strings.Join([]string{e.Action, e.Actor, e.Detail}, "|"))
		}
		return out
	}
	want := []string{
		"halt|oncall|調査",
		"halted|alice|transfer_funds 調査",
		"resume_denied|oncall|もう平気",
		"resume|manager|直した",
		"halt|halt-file|手で止めた",
		"halted|alice|transfer_funds 手で止めた",
		"resume|halt-file|停止のファイルが無いことを確かめた",
		"auto_allow|alice|transfer_funds",
	}
	if got := lines(svc.AuditWithoutRequest("manager")); !slices.Equal(got, want) {
		t.Errorf("依頼に結び付かない記録\n got %q\nwant %q", got, want)
	}
	wantRequest := []string{
		"open|alice|transfer_funds high",
		"approved|manager|",
		"reopen|oncall|調査",
		"halted|alice|transfer_funds 調査",
	}
	if got := lines(svc.Audit("alice", id)); !slices.Equal(got, wantRequest) {
		t.Errorf("依頼の記録\n got %q\nwant %q", got, wantRequest)
	}
}

func TestBeforeToolStopsDuringHalt(t *testing.T) {
	t.Parallel()
	testCases := map[string]struct {
		amount float64
	}{
		"低リスク":          {amount: 50_000},
		"承認済みの高リスク":     {amount: 1_500_000},
		"承認があっても通さない操作": {amount: 200_000_000},
	}
	for tn, tc := range testCases {
		t.Run(tn, func(t *testing.T) {
			t.Parallel()
			e := newEnv(t)
			if tc.amount == 1_500_000 {
				id := e.ask(t, "alice", tc.amount)[0]["request_id"].(string)
				if err := e.svc.Decide("manager", id, true); err != nil {
					t.Fatal(err)
				}
			}
			if err := e.svc.Halt("manager", "誤送金の調査"); err != nil {
				t.Fatal(err)
			}
			got := e.ask(t, "alice", tc.amount)
			if len(got) != 1 || got[0]["status"] != "halted" || got[0]["reason"] != "誤送金の調査" {
				t.Errorf("停止中のツールの結果 = %v", got)
			}
			if len(*e.executed) != 0 {
				t.Errorf("停止中に実行された: %v", *e.executed)
			}
		})
	}
}
