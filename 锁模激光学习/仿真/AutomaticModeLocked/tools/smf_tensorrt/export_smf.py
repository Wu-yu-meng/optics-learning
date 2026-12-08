#!/usr/bin/env python3
"""导出完整FFT和Kerr计算图，并构建本机GPU使用的TensorRT引擎。"""

import argparse
import ctypes
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import tensorrt as trt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "smf_openvino"))
from export_smf import SMFGraph, fft_reference, pack_field, unpack_field


PROJECT_DIRECTORY = Path(__file__).resolve().parents[2]


class TensorRTSMFGraph(SMFGraph):
    def fft(self, field, length, batch, inverse):
        #TensorRT通过cuFFT计算完整N点变换，非2次幂长度也不需要分解ONNX图。
        return self.operation("DFT", field, axis=-2, inverse=int(inverse), onesided=0)


class CUDA:
    def __init__(self):
        packages = next((Path(sys.prefix) / "lib").glob("python*/site-packages/nvidia"))
        #Python进程也需要显式加载cuFFT及其依赖；C++端由构建时的RPATH定位。
        self.dependencies = [ctypes.CDLL(str(packages / relative), mode=ctypes.RTLD_GLOBAL) for relative in
                             ("nvjitlink/lib/libnvJitLink.so.12", "cufft/lib/libcufft.so.11")]
        library = packages / "cuda_runtime/lib/libcudart.so.12"
        self.library = ctypes.CDLL(str(library), mode=ctypes.RTLD_GLOBAL)
        signatures = {
            "cudaMalloc": ([ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t], ctypes.c_int),
            "cudaFree": ([ctypes.c_void_p], ctypes.c_int),
            "cudaMemcpy": ([ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int], ctypes.c_int),
            "cudaStreamCreate": ([ctypes.POINTER(ctypes.c_void_p)], ctypes.c_int),
            "cudaStreamDestroy": ([ctypes.c_void_p], ctypes.c_int),
            "cudaStreamSynchronize": ([ctypes.c_void_p], ctypes.c_int),
            "cudaDeviceGetAttribute": ([ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int], ctypes.c_int),
        }
        for name, (arguments, result) in signatures.items():
            function = getattr(self.library, name)
            function.argtypes, function.restype = arguments, result

    def call(self, name, *arguments):
        status = getattr(self.library, name)(*arguments)
        if status != 0:
            raise RuntimeError(f"{name}失败，CUDA错误码={status}")

    def capability(self):
        major, minor = ctypes.c_int(), ctypes.c_int()
        self.call("cudaDeviceGetAttribute", ctypes.byref(major), 75, 0)
        self.call("cudaDeviceGetAttribute", ctypes.byref(minor), 76, 0)
        return f"{major.value}.{minor.value}"


def validate_engine(engine_path, parameters, sample_size, sample_stride_fs, gaussian, iterations, cuda, logger):
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(engine_path.read_bytes())
    if engine is None:
        raise RuntimeError("无法读取TensorRT引擎")
    context = engine.create_execution_context()
    device_input, device_output, stream = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p()
    byte_count = 4 * sample_size * np.dtype(np.float16).itemsize
    cuda.call("cudaMalloc", ctypes.byref(device_input), byte_count)
    try:
        cuda.call("cudaMalloc", ctypes.byref(device_output), byte_count)
        cuda.call("cudaStreamCreate", ctypes.byref(stream))
        context.set_tensor_address("optical_field", device_input.value)
        context.set_tensor_address("propagated_field", device_output.value)
        time_fs = (np.arange(sample_size) - sample_size // 2) * sample_stride_fs
        amplitude = np.exp(-2 * np.log(2) * (time_fs / gaussian["fwhm_time_fs"])**2)
        angle, phase = np.deg2rad(gaussian["polarization_angle_deg"]), np.deg2rad(gaussian["relative_phase_deg"])
        field = np.stack((np.cos(angle) * amplitude, np.sin(angle) * np.exp(1j * phase) * amplitude)).astype(np.complex128)
        field *= np.sqrt(gaussian["peak_power_w"])
        strong = field * np.sqrt(200.0 / gaussian["peak_power_w"])
        boundary = np.roll(strong * np.exp(0.3j * (time_fs / gaussian["fwhm_time_fs"])**2), sample_size // 2, axis=1)
        boundary[1] *= np.exp(0.7j)
        reports = []
        for name, original in (("initial_gaussian", field), ("200W_gaussian", strong), ("chirped_boundary", boundary)):
            expected = fft_reference(original, parameters, sample_stride_fs)
            packed, output = pack_field(original), np.empty((1, 4, sample_size), dtype=np.float16)
            cuda.call("cudaMemcpy", device_input, packed.ctypes.data, byte_count, 1)
            if not context.execute_async_v3(stream.value):
                raise RuntimeError("TensorRT预热失败")
            cuda.call("cudaStreamSynchronize", stream)
            started = time.perf_counter()
            for _ in range(iterations):
                if not context.execute_async_v3(stream.value):
                    raise RuntimeError("TensorRT推理失败")
            cuda.call("cudaStreamSynchronize", stream)
            gpu_ms = (time.perf_counter() - started) * 1000 / iterations
            cuda.call("cudaMemcpy", output.ctypes.data, device_output, byte_count, 2)
            actual = unpack_field(output)
            field_error = float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))
            energy_error = float(abs(np.sum(abs(actual)**2) - np.sum(abs(expected)**2)) / np.sum(abs(expected)**2))
            report = dict(case=name, relative_complex_field_error=field_error, relative_energy_error=energy_error,
                          tensorrt_inference_ms=gpu_ms,
                          within_5_percent=bool(np.isfinite(field_error) and field_error <= 0.05 and energy_error <= 0.05))
            reports.append(report)
            print("[TensorRT CHECK] " + json.dumps(report), flush=True)
        return reports
    finally:
        if stream.value:
            cuda.call("cudaStreamSynchronize", stream)
            cuda.call("cudaStreamDestroy", stream)
        if device_output.value:
            cuda.call("cudaFree", device_output)
        cuda.call("cudaFree", device_input)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_DIRECTORY / "config/config.json")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--sample-size", type=int)
    parser.add_argument("--ensure", action="store_true")
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--iterations", type=int, default=10)
    arguments = parser.parse_args()
    path = arguments.config.resolve()
    config = json.loads(path.read_text(encoding="utf-8"))
    settings, gaussian = config["basic_config"]["SMF"], config["basic_config"]["init_gauss_optical_field"]
    sample_size = arguments.sample_size if arguments.sample_size is not None else gaussian["sample_size"]
    sample_stride_fs = gaussian["sample_stride_fs"]
    if sample_size < 1 or sample_stride_fs <= 0 or settings["step_length_m"] <= 0 or arguments.iterations < 1:
        raise ValueError("采样数、采样间隔、分段长度和验证次数必须为正")
    if arguments.sample_size is not None and arguments.output_dir is None:
        raise ValueError("独立网格验证需要--output-dir，避免覆盖正式模型")
    output_directory = (arguments.output_dir or path.parent / settings.get("tensorrt_model_directory", "../models/smf_tensorrt")).resolve()
    output_directory.mkdir(parents=True, exist_ok=True)
    cuda = CUDA()
    logger = trt.Logger(trt.Logger.WARNING)
    trt.init_libnvinfer_plugins(logger, "")
    source_hash = hashlib.sha256(Path(__file__).read_bytes() +
        (Path(__file__).resolve().parents[1] / "smf_openvino/export_smf.py").read_bytes()).hexdigest()
    failed = False
    for element in config["elements"]:
        if element["type"] != "SMF":
            continue
        parameters = dict(element["parameters"], step_length_m=settings["step_length_m"])
        metadata = dict(parameters, sample_size=sample_size, sample_stride_fs=sample_stride_fs,
                        precision="fp16", fft_compute_precision="fp32", dispersion="fft",
                        fft_algorithm="cufft",
                        algorithm="symmetric_ssfm_merged_half_steps_v1",
                        tensorrt_version=trt.__version__, cuda_compute_capability=cuda.capability(),
                        exporter_sha256=source_hash)
        onnx_path = output_directory / (element["name"] + ".onnx")
        engine_path, report_path = onnx_path.with_suffix(".engine"), onnx_path.with_suffix(".json")
        if arguments.ensure and not arguments.validate and all(x.is_file() for x in (onnx_path, engine_path, report_path)):
            cached = json.loads(report_path.read_text(encoding="utf-8"))
            if all(cached.get(key) == value for key, value in metadata.items()):
                print(f"[TensorRT EXPORT] {element['name']}，N={sample_size}，配置匹配，复用已有引擎", flush=True)
                continue
        print(f"[TensorRT EXPORT] {element['name']}，N={sample_size}，FP16时域/FP32 FFT，构建整根SMF引擎", flush=True)
        graph, segments = TensorRTSMFGraph(parameters, sample_size, sample_stride_fs).build()
        onnx.helper.set_model_props(graph, {"smf": json.dumps(metadata)})
        onnx.save(graph, str(onnx_path))
        builder = trt.Builder(logger)
        network = builder.create_network()
        onnx_parser = trt.OnnxParser(network, logger)
        if not onnx_parser.parse_from_file(str(onnx_path)):
            raise RuntimeError("ONNX解析失败：\n" + "\n".join(str(onnx_parser.get_error(i)) for i in range(onnx_parser.num_errors)))
        options = builder.create_builder_config()
        options.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 512 * 1024 * 1024)
        options.clear_flag(trt.BuilderFlag.TF32)
        options.builder_optimization_level = 3
        started = time.perf_counter()
        serialized = builder.build_serialized_network(network, options)
        if serialized is None:
            raise RuntimeError("TensorRT构建失败，未覆盖原有引擎")
        temporary_path = engine_path.with_suffix(".engine.tmp")
        temporary_path.write_bytes(bytes(serialized))
        temporary_path.replace(engine_path)
        report = dict(metadata, segment_count=segments, build_seconds=time.perf_counter() - started)
        if arguments.validate:
            report["validation"] = validate_engine(engine_path, parameters, sample_size, sample_stride_fs,
                                                   gaussian, arguments.iterations, cuda, logger)
            failed |= not all(result["within_5_percent"] for result in report["validation"])
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=4) + "\n", encoding="utf-8")
        print(f"[TensorRT EXPORT] 已保存：{engine_path}，构建耗时={report['build_seconds']:.2f}s", flush=True)
    if failed:
        raise RuntimeError("存在超过5%的数值误差，请查看验证报告")


if __name__ == "__main__":
    main()
