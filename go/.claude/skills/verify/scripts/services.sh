#!/usr/bin/env bash
# 使い方（go/ で実行）: services.sh start | call <利用者 か -> <サービス/メソッド> <JSON> | tools <RUN> | stop <RUN>
set -euo pipefail

PORTS=(29912 29920 29930 29940)
BIN=$PWD/bin/verify

launch() {
  local name=$1
  shift
  env "$@" nohup "$BIN/$name" >"$RUN/$name.log" 2>&1 &
  echo $! >"$RUN/$name.pid"
}

start() {
  local cmd port busy=0
  for cmd in buf jq lsof nc; do
    command -v "$cmd" >/dev/null || { echo "NG: $cmd が無い" >&2; exit 1; }
  done
  for port in "${PORTS[@]}"; do
    if lsof -nP -iTCP:"$port" -sTCP:LISTEN; then busy=1; fi
  done
  if [ "$busy" = 1 ]; then
    echo "NG: 上のプロセスがポートを使っている。古いバイナリに問い合わせるので起動しない" >&2
    exit 1
  fi

  RUN=$(mktemp -d "$(cd "${TMPDIR:-/tmp}" && pwd)/agent-verify.XXXXXX")
  go build -o "$BIN/" ./cmd/conversation-server ./cmd/knowledge-server ./cmd/action-server ./cmd/ops-demo-agent

  launch conversation-server CONVERSATION_PORT=29920 CONVERSATION_DSN="file:$RUN/conversation.db"
  launch knowledge-server KNOWLEDGE_PORT=29930
  launch action-server ACTION_PORT=29940 ACTION_APPROVERS=manager ACTION_STOPPERS=oncall ACTION_HALT_FILE="$RUN/halt"
  launch ops-demo-agent PORT=29912 \
    CONVERSATION_URL=http://127.0.0.1:29920 KNOWLEDGE_URL=http://127.0.0.1:29930 ACTION_URL=http://127.0.0.1:29940 \
    OTEL_TRACES_EXPORTER=console OTEL_BSP_SCHEDULE_DELAY=100 OTEL_METRICS_EXPORTER=none OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT=1

  local _ ready pid_file
  for _ in $(seq 50); do
    ready=1
    for port in "${PORTS[@]}"; do nc -z 127.0.0.1 "$port" 2>/dev/null || ready=0; done
    [ "$ready" = 1 ] && break
    sleep 0.2
  done
  for pid_file in "$RUN"/*.pid; do
    if ! kill -0 "$(cat "$pid_file")" 2>/dev/null; then
      ready=0
      tail -n 3 "${pid_file%.pid}.log" >&2
    fi
  done
  if [ "$ready" = 0 ]; then
    echo "NG: 起動しないサービスがある" >&2
    stop "$RUN"
    exit 1
  fi
  echo "RUN=$RUN"
}

call() {
  local port headers=()
  case "$2" in
    agent.*) port=29912 ;;
    conversation.*) port=29920 ;;
    knowledge.*) port=29930 ;;
    action.*) port=29940 ;;
    *) echo "NG: 知らないサービス $2" >&2; exit 2 ;;
  esac
  [ "$1" = - ] || headers=(-H "X-User-Id: $1")
  { buf curl --schema proto ${headers[@]+"${headers[@]}"} -d "$3" "http://127.0.0.1:$port/$2" 2>&1 || true; } | jq -c .
}

# 応答には出ないツールの結果を、ops-demo-agent の trace から読む。trace は遅れて書かれるので少し待つ。
tools() {
  sleep 1
  jq -r 'select((.Name? // "") | startswith("execute_tool "))
    | .Name + " " + (.Attributes[] | select(.Key == "gcp.vertex.agent.tool_response") | .Value.Value)' \
    "$1/ops-demo-agent.log"
}

stop() {
  local pid_file pid
  for pid_file in "$1"/*.pid; do
    pid=$(cat "$pid_file")
    case "$(ps -o command= -p "$pid" 2>/dev/null)" in
      "$BIN/"*) kill -TERM "$pid" && echo "stopped $(basename "$pid_file" .pid)" ;;
    esac
  done
}

case "${1:-}" in
  start) start ;;
  call) shift; call "$@" ;;
  tools | stop) "$1" "${2:?RUN を渡す}" ;;
  *) sed -n 2p "$0" >&2; exit 2 ;;
esac
