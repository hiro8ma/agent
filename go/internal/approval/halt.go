package approval

import (
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"slices"
	"strings"
	"time"
)

// HaltFileActor はファイルを直接置いて止めたときの、止めた人の欄の値。
const HaltFileActor = "halt-file"

const noReason = "理由の記入なし"

var (
	ErrHalted     = errors.New("approval: 非常停止中")
	ErrNotStopper = errors.New("approval: 止める権限が無い")
	ErrHaltFile   = errors.New("approval: 停止のファイルを書き換えられない")
)

// Halt は非常停止の記録。停止中に断るときは、これをエラーとして返す。
type Halt struct {
	Actor  string    `json:"actor"`
	Reason string    `json:"reason"`
	At     time.Time `json:"at"`
}

func (h *Halt) Error() string { return ErrHalted.Error() + ": " + h.Reason }

func (h *Halt) Unwrap() error { return ErrHalted }

// WithBrake は承認者のほかに止められる利用者と、停止を残すファイルを決める。
// ファイルがある間と、有無を確かめられない間は止まる。file が空なら、停止はメモリだけに持つ。
func (s *Service) WithBrake(stoppers []string, file string) *Service {
	s.stoppers, s.haltFile = stoppers, file
	return s
}

// Halt はすべての操作を止め、承認済みで未実行の依頼を承認待ちに戻す。
// ファイルに残せなくても止まったままにし、ErrHaltFile を返す。
func (s *Service) Halt(actor, reason string) error {
	s.lock()
	defer s.mu.Unlock()
	if !slices.Contains(s.approvers, actor) && !slices.Contains(s.stoppers, actor) {
		return ErrNotStopper
	}
	if reason == "" {
		reason = noReason
	}
	s.manual = &Halt{Actor: actor, Reason: reason, At: time.Now()}
	s.enterHaltLocked(s.manual)
	if s.haltFile == "" {
		return nil
	}
	b, err := json.Marshal(s.manual)
	if err == nil {
		err = os.WriteFile(s.haltFile, b, 0o600)
	}
	if err != nil {
		return fmt.Errorf("%w。止まっているが、再起動で外れる: %w", ErrHaltFile, err)
	}
	return nil
}

// Resume は停止を解く。承認者だけができる。停止のファイルを消せなければ、止まったままにする。
func (s *Service) Resume(actor, reason string) error {
	s.lock()
	defer s.mu.Unlock()
	if reason == "" {
		reason = noReason
	}
	if !slices.Contains(s.approvers, actor) {
		s.auditLocked("", "resume_denied", actor, reason)
		return ErrNotApprover
	}
	if s.halt == nil {
		return nil
	}
	if s.haltFile != "" {
		if err := os.Remove(s.haltFile); err != nil && !errors.Is(err, fs.ErrNotExist) {
			return fmt.Errorf("%w。止まったままにする: %w", ErrHaltFile, err)
		}
	}
	s.manual, s.halt = nil, nil
	s.auditLocked("", "resume", actor, reason)
	return nil
}

// HaltStatus は今の停止を返す。止まっていなければ nil。
func (s *Service) HaltStatus() *Halt {
	s.lock()
	defer s.mu.Unlock()
	return s.halt
}

// lock はロックを取り、停止のファイルを見直す。ファイルを直接置いた停止は Halt を通らないため、どの操作の前にも見る。
func (s *Service) lock() {
	s.mu.Lock()
	h := s.manual
	if h == nil {
		h = readHaltFile(s.haltFile)
	}
	switch {
	case h != nil && s.halt == nil:
		s.enterHaltLocked(h)
	case h == nil && s.halt != nil:
		s.auditLocked("", "resume", HaltFileActor, "停止のファイルが無いことを確かめた")
	}
	s.halt = h
}

func (s *Service) enterHaltLocked(h *Halt) {
	s.halt = h
	s.log = append(s.log, AuditEntry{Action: "halt", Actor: h.Actor, At: h.At, Detail: h.Reason})
	for _, r := range s.requests {
		if r.Status == Approved {
			r.Status, r.Approver = Pending, ""
			s.auditLocked(r.ID, "reopen", h.Actor, h.Reason)
		}
	}
}

func (s *Service) refuseLocked(id, actor, operation string) *Halt {
	if s.halt != nil {
		s.auditLocked(id, "halted", actor, operation+" "+s.halt.Reason)
	}
	return s.halt
}

func readHaltFile(path string) *Halt {
	if path == "" {
		return nil
	}
	info, err := os.Lstat(path)
	if errors.Is(err, fs.ErrNotExist) {
		return nil
	}
	if err != nil {
		return &Halt{Actor: HaltFileActor, Reason: "停止のファイルの有無を確かめられない", At: time.Now()}
	}
	h := &Halt{Actor: HaltFileActor, Reason: "停止のファイルが置かれている", At: info.ModTime()}
	b, err := os.ReadFile(path) //nolint:gosec // パスは運用者が環境変数で与える値で、利用者の入力ではない
	if err == nil && json.Unmarshal(b, h) != nil {
		if text := strings.TrimSpace(strings.ToValidUTF8(string(b), "")); text != "" {
			h.Reason = text
		}
	}
	return h
}
