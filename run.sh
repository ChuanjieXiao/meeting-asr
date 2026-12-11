#!/usr/bin/env bash
# meeting-asr — one command starts everything.
#
#   ./run.sh                 start ASR + UI, open the browser
#   ./run.sh capture [secs]  terminal capture instead of the web UI
#
# All settings come from config.yaml.
set -uo pipefail
cd "$(dirname "$0")"
ROOT_DIR="$(pwd)"

PY=.venv/bin/python
export PATH="$HOME/.local/bin:$PATH"

if [[ ! -x "$PY" ]]; then
  echo "error: virtualenv missing. Run:" >&2
  echo "  uv venv --python 3.12 .venv" >&2
  echo "  uv pip install --python .venv/bin/python 'whisperlivekit[mlx-whisper]'" >&2
  exit 1
fi

cmd="${1:-start}"

# Read one setting from config.yaml.
cfg() { "$PY" -c "from cfg_loader import config; print($1)"; }

stop_existing() {
  # Free our own ports so a stale run never blocks a restart.
  for port in "$(cfg 'config.asr["port"]')" "$(cfg 'config.ui["port"]')"; do
    local pids
    pids=$(lsof -nP -iTCP:"$port" -sTCP:LISTEN -t 2>/dev/null)
    if [[ -n "$pids" ]]; then
      echo "port $port in use, stopping old process..." >&2
      kill -9 $pids 2>/dev/null
    fi
  done
  pkill -9 -f 'tap-capture --stream' 2>/dev/null
  sleep 1
}

wait_for() {
  local url=$1 name=$2 tries=$3
  for _ in $(seq 1 "$tries"); do
    if curl -s -m 2 -o /dev/null "$url" 2>/dev/null; then return 0; fi
    sleep 1
  done
  return 1
}

case "$cmd" in
  start)
    stop_existing

    asr_port=$(cfg 'config.asr["port"]')
    ui_port=$(cfg 'config.ui["port"]')
    ui_host=$(cfg 'config.ui["host"]')

    backend=$(cfg 'config.asr["backend"]')
    policy=$(cfg 'config.asr["backend_policy"]')
    model_dir=$(cfg 'config.model_dir')
    language=$(cfg 'config.asr["language"]')
    asr_host=$(cfg 'config.asr["host"]')
    vac=$(cfg 'config.asr["vac_chunk_size"]')
    vad_on=$(cfg '"1" if config.asr["vad"] else "0"')
    log_level=$(cfg 'config.asr["log_level"]')

    extra=()
    if [[ "$vad_on" != "1" ]]; then extra+=(--no-vac); fi

    # SimulStreaming loads the model in two halves: a CTranslate2 encoder
    # (fast) and a PyTorch/safetensors decoder (required by its AlignAtt
    # head). LocalAgreement instead takes a single CT2 directory.
    # --vac-chunk-size is a LocalAgreement knob. SimulStreaming does its own
    # buffering, and forcing a 40 ms chunk makes it emit an empty transcript.
    vac_args=()
    if [[ "$policy" != "simulstreaming" ]]; then
      vac_args=(--vac-chunk-size "$vac")
    fi

    model_args=()
    if [[ "$policy" == "simulstreaming" ]]; then
      enc_dir=$(cfg 'config.path(config.asr["simulstreaming_encoder_dir"])')
      dec_dir=$(cfg 'config.path(config.asr["simulstreaming_decoder_dir"])')
      if [[ -d "$enc_dir" && -d "$dec_dir" ]]; then
        model_args=(--encoder-model-path "$enc_dir" --model "$dec_dir")
      else
        echo "error: simulstreaming model dirs missing:" >&2
        echo "  encoder: $enc_dir" >&2
        echo "  decoder: $dec_dir" >&2
        exit 1
      fi
    else
      model_args=(--model_dir "$model_dir")
    fi

    echo "starting ASR ($backend / $policy)..." >&2
    # NOTE: use the wlk entry script, NOT "python -m whisperlivekit.cli".
    # cli.py lacks an __main__ guard and calls serve_main() at import time, so
    # module invocation bypasses subcommand parsing and exits silently.
    HF_HUB_OFFLINE=1 "$PY" "$ROOT_DIR/wlk_launch.py" serve \
      --backend "$backend" \
      --backend-policy "$policy" \
      ${model_args[@]+"${model_args[@]}"} \
      --language "$language" \
      --host "$asr_host" \
      --port "$asr_port" \
      ${vac_args[@]+"${vac_args[@]}"} \
      --log-level "$log_level" \
      ${extra[@]+"${extra[@]}"} \
      --pcm-input > /tmp/meeting-asr-server.log 2>&1 &
    asr_pid=$!

    # Loading the model takes ~30s; give it room before declaring failure.
    if ! wait_for "http://$asr_host:$asr_port/health" "ASR" 90; then
      echo "error: ASR did not become ready. Log:" >&2
      tail -20 /tmp/meeting-asr-server.log >&2
      kill -9 "$asr_pid" 2>/dev/null
      exit 1
    fi
    echo "ASR ready on http://$asr_host:$asr_port" >&2

    echo "starting UI..." >&2
    "$PY" server.py > /tmp/meeting-asr-ui.log 2>&1 &
    ui_pid=$!

    if ! wait_for "http://$ui_host:$ui_port/" "UI" 30; then
      echo "error: UI did not start. Log:" >&2
      tail -20 /tmp/meeting-asr-ui.log >&2
      kill -9 "$asr_pid" "$ui_pid" 2>/dev/null
      exit 1
    fi

    url="http://$ui_host:$ui_port/"
    echo "" >&2
    echo "  meeting-asr 已启动：$url" >&2
    echo "  打开页面即自动开始采集，按 Ctrl+C 停止全部服务" >&2
    echo "" >&2
    open "$url" 2>/dev/null || true

    # Ctrl+C (or the shell exiting) tears down both children.
    cleanup() {
      echo "" >&2
      echo "stopping..." >&2
      kill "$ui_pid" "$asr_pid" 2>/dev/null
      pkill -9 -f 'tap-capture --stream' 2>/dev/null
      wait 2>/dev/null
      echo "stopped." >&2
    }
    trap cleanup INT TERM EXIT

    # Keep the foreground alive; if either child dies, report it.
    while true; do
      if ! kill -0 "$asr_pid" 2>/dev/null; then
        echo "error: ASR exited. Log:" >&2; tail -20 /tmp/meeting-asr-server.log >&2; exit 1
      fi
      if ! kill -0 "$ui_pid" 2>/dev/null; then
        echo "error: UI exited. Log:" >&2; tail -20 /tmp/meeting-asr-ui.log >&2; exit 1
      fi
      sleep 2
    done
    ;;

  *)
    echo "usage: $0" >&2
    exit 2
    ;;
esac
