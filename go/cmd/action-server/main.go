// Package main は変更系の操作の承認を扱う ActionService の起動口。
//
// 環境変数
//
//	ACTION_PORT       待ち受けるポート（既定 19940）
//	ACTION_APPROVERS  高リスクの操作の承認と、非常停止とその解除ができる利用者（カンマ区切り）
//	ACTION_STOPPERS   非常停止だけができる利用者（カンマ区切り）
//	ACTION_HALT_FILE  停止を残すファイル。ある間は止まる。再開のときに消すので、専用のパスにする（既定は無しで、再起動で停止が外れる）
//
// ACTION_URL を使わずプロセス内の窓口で動くエージェントには、停止の RPC が届かない。同じ ACTION_HALT_FILE を渡して止める。
// 手で置いたファイルも Resume で戻す。手で消すと、停止の前の承認が残ることがある。
package main

import (
	"context"
	"log/slog"
	"net/http"
	"os"

	"github.com/hiro8ma/agent/go/internal/action"
	"github.com/hiro8ma/agent/go/internal/action/adapter"
	"github.com/hiro8ma/agent/go/internal/lib/libconnect"
	"github.com/hiro8ma/agent/go/internal/lib/liblog"
	"github.com/hiro8ma/agent/go/internal/lib/libotel"
	"github.com/hiro8ma/agent/go/internal/lib/libserver"
)

func main() {
	logger, err := liblog.InitFromEnv("action-server")
	if err != nil {
		slog.Error("ロガーを作れない", "error", err)
		os.Exit(1)
	}
	if err := run(context.Background(), logger); err != nil {
		logger.Error("server exited", "error", err)
		os.Exit(1)
	}
}

func run(ctx context.Context, logger *slog.Logger) error {
	shutdown, err := libotel.Setup(ctx, "action-server")
	if err != nil {
		return err
	}
	port := os.Getenv("ACTION_PORT")
	if port == "" {
		port = "19940"
	}
	local := action.NewLocalFromEnv()
	mux := http.NewServeMux()
	mux.Handle(adapter.NewHandler(local.Service, libconnect.HeaderAuthenticator))
	return libserver.Serve(ctx, logger, ":"+port, mux, shutdown)
}
