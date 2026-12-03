#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
state="${RAGLAB_NATIVE_LOG_DIR:-$root/runs/task009-services}"
mkdir -p "$state"
export RAGLAB_ROOT="$root"
export MLFLOW_DISABLE_TELEMETRY=true DO_NOT_TRACK=true OTEL_SDK_DISABLED=true
export STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
python_bin="$root/.venv/bin/python"
mlflow_dir="$root/runs/task008-mlflow"

running() {
    local pid_file="$state/$1.pid"
    [[ -f "$pid_file" ]] || return 1
    local pid
    read -r pid < "$pid_file"
    [[ "$pid" =~ ^[0-9]+$ && -r "/proc/$pid/cmdline" ]] || return 1
    local command
    command="$(tr '\0' ' ' < "/proc/$pid/cmdline")"
    case "$1" in
        api) [[ "$command" == *"raglab_app.api:create_app"* ]] ;;
        dashboard) [[ "$command" == *"streamlit run $root/dashboard.py"* ]] ;;
        mlflow)
            [[ "$command" == "$python_bin -m mlflow server "* && "$command" == *"$mlflow_dir/tracking.db"* ]] ||
            [[ "$command" == "$python_bin -m uvicorn --host 127.0.0.1 --port 5000 "* && "$command" == *"mlflow.server.fastapi_app:app"* ]]
            ;;
        *) return 1 ;;
    esac
}

start() {
    local name="$1"
    shift
    if running "$name"; then
        echo "$name is already running"
        return
    fi
    nohup "$python_bin" "$@" >"$state/$name.log" 2>&1 </dev/null &
    echo "$!" > "$state/$name.pid"
    echo "Started $name (log: $state/$name.log)"
}

case "${1:-start}" in
    start)
        [[ -x "$python_bin" ]] || { echo "Install the locked application environment first."; exit 1; }
        mkdir -p "$mlflow_dir/artifacts"
        start api -m uvicorn raglab_app.api:create_app --factory --host 127.0.0.1 --port 8000 --no-access-log
        start dashboard -m streamlit run "$root/dashboard.py" --server.address 127.0.0.1 --server.port 8501
        start mlflow -m mlflow server --host 127.0.0.1 --port 5000 --workers 1 \
            --backend-store-uri "sqlite:///$mlflow_dir/tracking.db" \
            --default-artifact-root "$mlflow_dir/artifacts" --no-serve-artifacts
        ;;
    status)
        for name in api dashboard mlflow; do
            if running "$name"; then echo "$name running"; else echo "$name stopped"; fi
        done
        ;;
    stop)
        for name in dashboard api mlflow; do
            if running "$name"; then
                read -r pid < "$state/$name.pid"
                kill -TERM "$pid"
                echo "Requested $name shutdown"
            fi
        done
        ;;
    *) echo "Usage: bash scripts/workbench.sh start|status|stop"; exit 2 ;;
esac
