#!/usr/bin/env python3
"""安装 NVIDIA 官方 CUDA 编译器及 CUB 头文件，复用现有 TensorRT 环境。"""

import concurrent.futures
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import urllib.request


def main():
    workspace = Path(__file__).resolve().parents[5]
    destination = workspace / "build/deps/edf-cuda"
    destination.mkdir(parents=True, exist_ok=True)
    base = "https://developer.download.nvidia.cn/compute/cuda/redist/"
    manifest = json.load(urllib.request.urlopen(base + "redistrib_12.9.1.json", timeout=60))

    def install(name):
        entry = manifest[name]["linux-x86_64"]
        archive = destination / Path(entry["relative_path"]).name
        if not archive.exists() or hashlib.sha256(archive.read_bytes()).hexdigest() != entry["sha256"]:
            print(f"[EDF CUDA] 下载 {name}，{int(entry['size']) / 1024**2:.1f} MiB", flush=True)
            with urllib.request.urlopen(base + entry["relative_path"], timeout=60) as source, archive.open("wb") as target:
                shutil.copyfileobj(source, target)
        if hashlib.sha256(archive.read_bytes()).hexdigest() != entry["sha256"]:
            raise RuntimeError(f"{name} 文件摘要不匹配")
        with tarfile.open(archive) as package:
            package.extractall(destination)
        return destination / archive.name.removesuffix(".tar.xz")

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        directories = list(pool.map(install, ("cuda_nvcc", "cuda_cccl", "cuda_cudart")))
    toolkit = destination / "toolkit"
    for directory in directories:
        shutil.copytree(directory, toolkit, dirs_exist_ok=True)
    # 优先复用工作区已安装的 NVIDIA cuRAND 头文件，设备端 Philox 无需额外运行库。
    existing=list((workspace/"build").glob("*-venv/lib/python*/site-packages/nvidia/curand/include/curand_kernel.h"))
    curand=existing[0].parent if existing else install("libcurand")/"include"
    shutil.copytree(curand,toolkit/"include",dirs_exist_ok=True)
    print(f"[EDF CUDA] 已准备：{toolkit / 'bin/nvcc'}", flush=True)


if __name__ == "__main__":
    main()
