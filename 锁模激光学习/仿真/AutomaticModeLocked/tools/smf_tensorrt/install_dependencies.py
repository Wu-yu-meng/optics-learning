#!/usr/bin/env python3
"""在工作区build目录安装TensorRT/CUDA依赖，不修改系统Python。"""

import argparse
import re
import subprocess
import sys
import urllib.request
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-pip", action="store_true")
    arguments = parser.parse_args()
    workspace = Path(__file__).resolve().parents[5]
    environment = workspace / "build/tensorrt-venv"
    if not (environment / "bin/python").exists():
        subprocess.run([sys.executable, "-m", "venv", "--system-site-packages", str(environment)], check=True)
    python = str(environment / "bin/python")
    if not arguments.skip_pip:
        subprocess.run([python, "-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel", "packaging"], check=True)
        subprocess.run([python, "-m", "pip", "install", "tensorrt-cu12==11.5.0.63", "onnx==1.16.2", "numpy<2",
                        "nvidia-cuda-runtime-cu12", "nvidia-cufft-cu12", "nvidia-cuda-nvcc-cu12",
                        "--extra-index-url", "https://pypi.nvidia.com/"], check=True)
    #pip包提供运行库，C++接口头文件使用对应版本的官方开源头文件。
    include = workspace / "build/deps/tensorrt/include"
    include.mkdir(parents=True, exist_ok=True)
    pending, seen = ["NvInfer.h", "NvInferPlugin.h", "NvInferVersion.h"], set()
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        seen.add(name)
        destination = include / name
        if not destination.is_file():
            url = "https://raw.githubusercontent.com/NVIDIA/TensorRT/release/11.5/include/" + name
            destination.write_bytes(urllib.request.urlopen(url, timeout=60).read())
        pending.extend(re.findall(r'#include [<"](Nv[^>"/]+\.h)[>"]', destination.read_text()))
    print(f"[TensorRT SETUP] Python={python}\n[TensorRT SETUP] C++ headers={include}")


if __name__ == "__main__":
    main()
