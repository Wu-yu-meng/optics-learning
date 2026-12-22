#!/usr/bin/env bash
set -euo pipefail

training_directory="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
workspace_directory="$(dirname -- "$training_directory")"
mkdir -p "$training_directory/artifacts"
background_log="$training_directory/artifacts/overnight-$(date +%Y%m%d-%H%M%S).log"

# 创建独立进程会话，并在轮训期间阻止自动休眠；结束后自动释放。
"$workspace_directory/build/rl-training-venv/bin/python" - "$training_directory" "$background_log" "$@" <<'PY'
from pathlib import Path
import subprocess
import sys

directory = Path(sys.argv[1])
log_path = Path(sys.argv[2])
command = ["systemd-inhibit", "--what=sleep:idle", "--mode=block", "--who=OpticsSAC",
           "--why=Optical cavity SAC overnight training", sys.executable, "-u",
           str(directory / "shell/overnight.py"), *sys.argv[3:]]
with log_path.open("w") as log:
    process = subprocess.Popen(command, cwd=directory.parent, stdin=subprocess.DEVNULL,
                               stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
print(f"[Overnight] launcher_pid={process.pid}")
print(f"[Overnight] log={log_path}")
PY
