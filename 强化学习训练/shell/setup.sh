#!/usr/bin/env bash
set -euo pipefail
training_directory="$(cd -- "$(dirname -- "$0")/.." && pwd)"
workspace_directory="$(dirname -- "$training_directory")"
training_python="$workspace_directory/build/rl-training-venv/bin/python"

if [[ ! -x "$training_python" ]]; then
    /usr/bin/python3 -m venv "$workspace_directory/build/rl-training-venv"
fi
if [[ ! -d "$training_directory/rl-baselines3-zoo/.git" ]]; then
    git clone --depth 1 --branch v2.9.2 https://github.com/DLR-RM/rl-baselines3-zoo.git \
        "$training_directory/rl-baselines3-zoo"
fi
"$training_python" -m pip install --timeout 120 'pip==25.3' --index-url https://pypi.tuna.tsinghua.edu.cn/simple
"$training_python" -m pip install --timeout 120 --no-cache-dir 'torch==2.8.0+cu128' --index-url https://download.pytorch.org/whl/cu128 --extra-index-url https://pypi.tuna.tsinghua.edu.cn/simple
cd -- "$training_directory"
"$training_python" -m pip install --timeout 120 -r requirements.txt --index-url https://pypi.tuna.tsinghua.edu.cn/simple
cmake -S "$workspace_directory/锁模激光学习/仿真" -B "$workspace_directory/build/workspace" \
    -DCMAKE_BUILD_TYPE=Release -DOPTICS_ENABLE_RL_PYTHON=ON -DPython_EXECUTABLE="$training_python"
cmake --build "$workspace_directory/build/workspace" --target AutomaticModeLocked optics_rl -j 8
