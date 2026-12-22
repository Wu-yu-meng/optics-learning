#!/usr/bin/env python3
"""将完整 EDF 的动态增益、增益带宽及频域噪声叠加构建为一次 TensorRT 推理。"""

import argparse
import ctypes
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
import numpy as np
import tensorrt as trt

PROJECT = Path(__file__).resolve().parents[2]
WORKSPACE = PROJECT.parents[2]
_spec = importlib.util.spec_from_file_location("smf_trt_export", PROJECT / "tools/smf_tensorrt/export_smf.py")
_smf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_smf)
CUDA = _smf.CUDA

PARAMETERS = ("g_0_per_m", "saturation_energy_pj", "length_m", "gain_bandwidth_thz",
              "gain_recovery_time_s", "time_dependent_gain_per_m")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT / "config/config.json")
    parser.add_argument("--plugin", type=Path, default=WORKSPACE / "build/workspace/AutomaticModeLocked/libedf_trt_plugin.so")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--ensure", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    settings = config["basic_config"].get("EDF", {})
    grid = config["basic_config"]["init_gauss_optical_field"]
    output = (args.output_dir or args.config.resolve().parent / settings.get("tensorrt_model_directory", "../models/edf_tensorrt")).resolve()
    output.mkdir(parents=True, exist_ok=True)
    cuda = CUDA()
    library = ctypes.CDLL(str(args.plugin.resolve()), mode=ctypes.RTLD_GLOBAL)
    library.initEdfTensorRTPlugin.restype = ctypes.c_bool
    if not library.initEdfTensorRTPlugin():
        raise RuntimeError("EDF TensorRT 插件注册失败")
    logger = trt.Logger(trt.Logger.WARNING)
    creator = trt.get_plugin_registry().get_creator("OpticsEDF", "2", "")
    source_hash = hashlib.sha256(Path(__file__).read_bytes() + (Path(__file__).parent / "edf_plugin.cu").read_bytes()).hexdigest()
    for element in config["elements"]:
        p = element["parameters"]
        if element["type"] != "EDF" or p.get("backend", settings.get("backend", "cpu")) != "tensorrt":
            continue
        n = int(grid["sample_size"])
        parameters = {key: float(p.get(key, 0.0)) for key in PARAMETERS}
        if n < 1 or grid["sample_stride_fs"] <= 0 or parameters["saturation_energy_pj"] <= 0 or parameters["gain_bandwidth_thz"] <= 0:
            raise ValueError("EDF 网格、饱和能量和带宽必须为正")
        metadata = dict(parameters, sample_size=n, sample_stride_fs=float(grid["sample_stride_fs"]), noise_bandwidth_thz=float(p.get("noise_bandwidth_thz",10.0)),
                        precision="fp32", gain_state_precision="fp64", gain_state_encoding="float64_bits_in_int64",
                        algorithm="gdr_affine_scan_cufft_curand_v2", noise_rng="curand_philox4x32_10_or_cpu_input", tensorrt_version=trt.__version__,
                        cuda_compute_capability=cuda.capability(), exporter_sha256=source_hash,
                        plugin_sha256=hashlib.sha256(args.plugin.read_bytes()).hexdigest())
        engine_path = output / (element["name"] + ".engine")
        metadata_path = engine_path.with_suffix(".json")
        if args.ensure and engine_path.is_file() and metadata_path.is_file():
            saved = json.loads(metadata_path.read_text())
            if all(saved.get(key) == value for key, value in metadata.items()):
                print(f"[EDF TensorRT EXPORT] {element['name']}，N={n}，配置匹配，复用已有引擎", flush=True)
                continue
        print(f"[EDF TensorRT EXPORT] {element['name']}，N={n}，FP32 光场/FP64 增益状态", flush=True)
        builder = trt.Builder(logger)
        network = builder.create_network()
        optical = network.add_input("optical_field", trt.float32, (4, n))
        noise = network.add_input("ase_spectrum", trt.float32, (4, n))
        state = network.add_input("gain_state", trt.int64, (5,))
        size = np.array([n], dtype=np.int32)
        values = np.array([metadata["sample_stride_fs"], *(parameters[key] for key in PARAMETERS), metadata["noise_bandwidth_thz"]], dtype=np.float64)
        fields = trt.PluginFieldCollection([trt.PluginField("sample_size", size, trt.PluginFieldType.INT32),
                                           trt.PluginField("parameters", values, trt.PluginFieldType.FLOAT64)])
        plugin = creator.create_plugin("edf", fields, trt.TensorRTPhase.BUILD)
        layer = network.add_plugin_v3([optical, noise, state], [], plugin)
        for index, name in enumerate(("propagated_field", "next_gain_state")):
            layer.get_output(index).name = name
            network.mark_output(layer.get_output(index))
        options = builder.create_builder_config()
        options.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 512 * 1024**2)
        options.clear_flag(trt.BuilderFlag.TF32)
        started = time.perf_counter()
        serialized = builder.build_serialized_network(network, options)
        if serialized is None:
            raise RuntimeError("EDF TensorRT 引擎构建失败")
        temporary = engine_path.with_suffix(".engine.tmp")
        temporary.write_bytes(bytes(serialized))
        temporary.replace(engine_path)
        metadata["build_seconds"] = time.perf_counter() - started
        metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
        print(f"[EDF TensorRT EXPORT] 已保存 {engine_path}", flush=True)


if __name__ == "__main__":
    main()
