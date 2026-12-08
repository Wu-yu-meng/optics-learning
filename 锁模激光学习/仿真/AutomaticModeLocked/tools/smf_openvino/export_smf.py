#!/usr/bin/env python3
"""将配置中的整根SMF导出为FP16 ONNX和OpenVINO IR，不需要训练。"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import onnx
import openvino as ov
from onnx import TensorProto, helper, numpy_helper


PROJECT_DIRECTORY = Path(__file__).resolve().parents[2]


def segment_lengths(length_m, step_length_m):
    #与SMF::propagate使用相同的分段方法，保留最后不足一段的距离。
    remaining_length_m = length_m
    while remaining_length_m > 0.0:
        distance_m = min(step_length_m, remaining_length_m)
        yield distance_m
        remaining_length_m -= distance_m


class SMFGraph:
    def __init__(self, parameters, sample_size, sample_stride_fs):
        self.parameters = parameters
        self.sample_size = sample_size
        self.sample_stride_fs = sample_stride_fs
        self.nodes = []
        self.constants = []
        self.dispersion_phases = {}
        self.fft_constants = {}
        self.counter = 0
        self.inverse_sqrt_two = self.constant("inverse_sqrt_two", 1.0 / np.sqrt(2.0))
        self.two = self.constant("two", 2.0)

    def constant(self, name, value, dtype=np.float16):
        self.constants.append(numpy_helper.from_array(np.asarray(value, dtype=dtype), name))
        return name

    def operation(self, operation_type, *inputs, **attributes):
        self.counter += 1
        name = f"{operation_type}_{self.counter}"
        self.nodes.append(helper.make_node(operation_type, list(inputs), [name], name=name, **attributes))
        return name

    def split(self, field, count=4, axis=1):
        self.counter += 1
        names = [f"split_{self.counter}_{index}" for index in range(count)]
        self.nodes.append(helper.make_node("Split", [field], names, axis=axis))
        return names

    def scale(self, field, coefficient):
        return self.operation("Mul", field, coefficient)

    def reshape(self, field, shape):
        return self.operation("Reshape", field, self.cached_integer("shape_" + "_".join(map(str, shape)), shape))

    def complex_multiply(self, field, coefficient):
        real, imaginary = self.split(field, count=2, axis=-1)
        coefficient_real, coefficient_imaginary = self.split(coefficient, count=2, axis=-1)
        result_real = self.operation("Sub", self.scale(real, coefficient_real), self.scale(imaginary, coefficient_imaginary))
        result_imaginary = self.operation("Add", self.scale(real, coefficient_imaginary), self.scale(imaginary, coefficient_real))
        return self.operation("Concat", result_real, result_imaginary, axis=-1)

    def fft_constant(self, name, values):
        if name not in self.fft_constants:
            self.fft_constants[name] = self.constant(name, values, np.float32)
        return self.fft_constants[name]

    def fft(self, field, length, batch, inverse):
        #输入为[batch,N,2]。CPU后端只对2次幂调用原生FFT，其他长度做Cooley-Tukey分解。
        if length == 1:
            return field
        if length & (length - 1) == 0:
            return self.operation("DFT", field, axis=1, inverse=int(inverse), onesided=0)
        sign = 1.0 if inverse else -1.0
        prefix = f"fft_{length}_{int(inverse)}"
        if length <= 31:
            #很小的基数DFT用一个实数矩阵表达，是FFT分解中的基本运算。
            index = np.arange(length)
            phase = sign * 2.0 * np.pi * np.outer(index, index) / length
            real, imaginary = np.cos(phase), np.sin(phase)
            weights = np.empty((2 * length, 2 * length))
            weights[0::2, 0::2] = real
            weights[0::2, 1::2] = imaginary
            weights[1::2, 0::2] = -imaginary
            weights[1::2, 1::2] = real
            if inverse:
                weights /= length
            result = self.operation("MatMul", self.reshape(field, [batch, 2 * length]),
                                    self.fft_constant(prefix + "_matrix", weights))
            return self.reshape(result, [batch, length, 2])

        radix = length & -length
        if radix == 1:
            radix = next((factor for factor in range(3, int(np.sqrt(length)) + 1, 2)
                          if length % factor == 0), length)
        if radix == length:
            #大素数使用Bluestein算法，转换成2次幂FFT的循环卷积，仍精确保留N点DFT。
            fft_length = 1 << (2 * length - 2).bit_length()
            index = np.arange(length, dtype=np.float64)
            chirp = np.exp(sign * 1j * np.pi * (index**2 % (2 * length)) / length)
            chirp_values = np.stack((chirp.real, chirp.imag), axis=-1)[None]
            field = self.complex_multiply(field, self.fft_constant(prefix + "_chirp", chirp_values))
            padding = self.cached_integer(prefix + "_padding", [0, 0, 0, 0, fft_length - length, 0])
            field = self.operation("Pad", field, padding, mode="constant")
            kernel = np.zeros(fft_length, dtype=np.complex128)
            kernel[:length] = np.conjugate(chirp)
            kernel[-(length - 1):] = np.conjugate(chirp[1:][::-1])
            spectrum = np.fft.fft(kernel)
            weights = np.stack((spectrum.real, spectrum.imag), axis=-1)[None]
            field = self.operation("DFT", field, axis=1, inverse=0, onesided=0)
            field = self.complex_multiply(field, self.fft_constant(prefix + "_kernel_spectrum", weights))
            field = self.operation("DFT", field, axis=1, inverse=1, onesided=0)
            field = self.operation("Slice", field, self.cached_integer("slice_zero", [0]),
                self.cached_integer(prefix + "_slice_end", [length]), self.cached_integer("fft_axis", [1]))
            field = self.complex_multiply(field, self.fft_constant(prefix + "_chirp", chirp_values))
            if inverse:
                field = self.scale(field, self.fft_constant(prefix + "_normalization", 1.0 / length))
            return field

        remainder = length // radix
        field = self.reshape(field, [batch, remainder, radix, 2])
        field = self.operation("Transpose", field, perm=[0, 2, 1, 3])
        field = self.reshape(field, [batch * radix, remainder, 2])
        field = self.fft(field, remainder, batch * radix, inverse)
        field = self.reshape(field, [batch, radix, remainder, 2])
        field = self.operation("Transpose", field, perm=[0, 2, 1, 3])
        twiddle_name = prefix + "_twiddle"
        if twiddle_name not in self.fft_constants:
            phase = sign * 2.0 * np.pi * np.outer(np.arange(remainder), np.arange(radix)) / length
            twiddle = np.stack((np.cos(phase), np.sin(phase)), axis=-1)[None]
            self.fft_constant(twiddle_name, twiddle)
        field = self.complex_multiply(field, self.fft_constants[twiddle_name])
        field = self.reshape(field, [batch * remainder, radix, 2])
        field = self.fft(field, radix, batch * remainder, inverse)
        field = self.reshape(field, [batch, remainder, radix, 2])
        field = self.operation("Transpose", field, perm=[0, 2, 1, 3])
        return self.reshape(field, [batch, length, 2])

    def xy_to_uv(self, field):
        #U=(X+iY)/sqrt(2)，V=(X-iY)/sqrt(2)。
        xr, xi, yr, yi = self.split(field)
        channels = [
            self.operation("Sub", xr, yi),
            self.operation("Add", xi, yr),
            self.operation("Add", xr, yi),
            self.operation("Sub", xi, yr),
        ]
        return self.scale(self.operation("Concat", *channels, axis=1), self.inverse_sqrt_two)

    def uv_to_xy(self, field):
        ur, ui, vr, vi = self.split(field)
        channels = [
            self.operation("Add", ur, vr),
            self.operation("Add", ui, vi),
            self.operation("Sub", ui, vi),
            self.operation("Sub", vr, ur),
        ]
        return self.scale(self.operation("Concat", *channels, axis=1), self.inverse_sqrt_two)

    def dispersion(self, field, distance_m):
        if distance_m == 0.0 or self.parameters["beta2_ps2_per_km"] == 0.0:
            return field
        if distance_m not in self.dispersion_phases:
            #完整保留N个频率点，符号和单位与SMF::dispersion2一致。
            omega = 2.0 * np.pi * np.fft.fftfreq(self.sample_size, d=self.sample_stride_fs)
            phase = 0.5 * self.parameters["beta2_ps2_per_km"] * 1000.0 * distance_m * omega**2
            prefix = f"dispersion_phase_{len(self.dispersion_phases)}"
            real = self.constant(prefix + "_real", np.cos(phase).reshape(1, self.sample_size, 1))
            imaginary = self.constant(prefix + "_imaginary", np.sin(phase).reshape(1, self.sample_size, 1))
            #FP16保存频域相位，频谱运算提升到FP32，避免大窗口FFT的求和溢出。
            self.dispersion_phases[distance_m] = (
                self.operation("Cast", real, to=TensorProto.FLOAT),
                self.operation("Cast", imaginary, to=TensorProto.FLOAT))
        phase_real, phase_imaginary = self.dispersion_phases[distance_m]
        shape = self.cached_integer("polarization_shape", [1, 2, 2, self.sample_size])
        field = self.operation("Reshape", field, shape)
        field = self.operation("Transpose", field, perm=[0, 1, 3, 2])
        field = self.operation("Cast", field, to=TensorProto.FLOAT)
        field = self.reshape(field, [2, self.sample_size, 2])
        #最后一维的[实部,虚部]表达复数，完整保留N点频谱。
        spectrum = self.fft(field, self.sample_size, 2, inverse=False)
        real, imaginary = self.split(spectrum, count=2, axis=2)
        dispersed_real = self.operation("Sub", self.scale(real, phase_real), self.scale(imaginary, phase_imaginary))
        dispersed_imaginary = self.operation("Add", self.scale(real, phase_imaginary), self.scale(imaginary, phase_real))
        spectrum = self.operation("Concat", dispersed_real, dispersed_imaginary, axis=2)
        #逆DFT自身包含1/N归一化，与cv::DFT_INVERSE|cv::DFT_SCALE一致。
        field = self.fft(spectrum, self.sample_size, 2, inverse=True)
        field = self.reshape(field, [1, 2, self.sample_size, 2])
        field = self.operation("Transpose", field, perm=[0, 1, 3, 2])
        field = self.operation("Reshape", field, self.cached_integer("field_shape", [1, 4, self.sample_size]))
        return self.operation("Cast", field, to=TensorProto.FLOAT16)

    def cached_integer(self, name, values):
        if not any(constant.name == name for constant in self.constants):
            self.constant(name, values, np.int64)
        return name

    def kerr(self, field, distance_m):
        if self.parameters["gamma_per_w_m"] == 0.0:
            return field
        ur, ui, vr, vi = self.split(field)
        power_u = self.operation("Add", self.scale(ur, ur), self.scale(ui, ui))
        power_v = self.operation("Add", self.scale(vr, vr), self.scale(vi, vi))
        coefficient = self.constant(f"kerr_coefficient_{self.counter}",
                                    2.0 * self.parameters["gamma_per_w_m"] * distance_m / 3.0)
        phase_u = self.scale(self.operation("Add", power_u, self.scale(power_v, self.two)), coefficient)
        phase_v = self.scale(self.operation("Add", power_v, self.scale(power_u, self.two)), coefficient)

        channels = []
        for real, imaginary, phase in ((ur, ui, phase_u), (vr, vi, phase_v)):
            cosine = self.operation("Cos", phase)
            sine = self.operation("Sin", phase)
            channels.append(self.operation("Sub", self.scale(real, cosine), self.scale(imaginary, sine)))
            channels.append(self.operation("Add", self.scale(real, sine), self.scale(imaginary, cosine)))
        return self.operation("Concat", *channels, axis=1)

    def build(self):
        #两个偏振的色散相同，线性偏振变换与色散可交换，只在整根光纤首尾变换。
        field = "optical_field"
        distances = list(segment_lengths(self.parameters["length_m"], self.parameters["step_length_m"]))
        if distances:
            field = self.xy_to_uv(field)
            previous_half = 0.0
            for distance in distances:
                field = self.dispersion(field, previous_half + distance / 2.0)
                field = self.kerr(field, distance)
                previous_half = distance / 2.0
            field = self.dispersion(field, previous_half)
            field = self.uv_to_xy(field)
        self.nodes.append(helper.make_node("Identity", [field], ["propagated_field"]))
        shape = [1, 4, self.sample_size]
        graph = helper.make_graph(self.nodes, "SMF_FFT_Kerr_FP16",
            [helper.make_tensor_value_info("optical_field", TensorProto.FLOAT16, shape)],
            [helper.make_tensor_value_info("propagated_field", TensorProto.FLOAT16, shape)], self.constants)
        model = helper.make_model(graph, producer_name="AutomaticModeLocked",
                                  opset_imports=[helper.make_opsetid("", 17)])
        model.ir_version = 9
        onnx.checker.check_model(model)
        return model, len(distances)


def fft_reference(field, parameters, sample_stride_fs):
    #双精度FFT基准，保持C++中的UV非线性公式和合并半步的传播次序。
    inverse_sqrt_two = 1.0 / np.sqrt(2.0)
    uv = np.stack((field[0] + 1j * field[1], field[0] - 1j * field[1])) * inverse_sqrt_two
    omega = 2.0 * np.pi * np.fft.fftfreq(field.shape[1], d=sample_stride_fs)
    phases = {}

    def dispersion(values, distance):
        if distance not in phases:
            phases[distance] = np.exp(0.5j * parameters["beta2_ps2_per_km"] * 1000.0 * distance * omega**2)
        return np.fft.ifft(np.fft.fft(values, axis=-1) * phases[distance], axis=-1)

    previous_half = 0.0
    for distance in segment_lengths(parameters["length_m"], parameters["step_length_m"]):
        uv = dispersion(uv, previous_half + distance / 2.0)
        power = np.abs(uv)**2
        phase = (2.0 * parameters["gamma_per_w_m"] * distance / 3.0) * (power + 2.0 * power[::-1])
        uv *= np.exp(1j * phase)
        previous_half = distance / 2.0
    if previous_half:
        uv = dispersion(uv, previous_half)
    return np.stack((uv[0] + uv[1], -1j * (uv[0] - uv[1]))) * inverse_sqrt_two


def pack_field(field):
    return np.stack((field[0].real, field[0].imag, field[1].real, field[1].imag))[None].astype(np.float16)


def unpack_field(values):
    values = values[0].astype(np.float64)
    return np.stack((values[0] + 1j * values[1], values[2] + 1j * values[3]))


def validate_model(model_path, parameters, grid, gaussian, device, iterations):
    #只比较一根SMF，不启动激光腔、UI或任何硬件。
    compiled = ov.Core().compile_model(str(model_path), device,
        {"PERFORMANCE_HINT": "LATENCY", "EXECUTION_MODE_HINT": "ACCURACY"})
    request = compiled.create_infer_request()
    time_fs = (np.arange(grid["sample_size"]) - grid["sample_size"] // 2) * grid["sample_stride_fs"]
    amplitude = np.exp(-2.0 * np.log(2.0) * time_fs**2 / gaussian["fwhm_time_fs"]**2)
    angle = np.deg2rad(gaussian["polarization_angle_deg"])
    phase = np.deg2rad(gaussian["relative_phase_deg"])
    field = np.stack((np.cos(angle) * amplitude, np.sin(angle) * np.exp(1j * phase) * amplitude))
    field = field.astype(np.complex128) * np.sqrt(gaussian["peak_power_w"])
    strong = field * np.sqrt(200.0 / gaussian["peak_power_w"])
    #加入不同偏振相位、啁啾，并把脉冲移到周期边界，检查偏振和循环填充。
    edge = np.roll(strong * np.exp(0.3j * (time_fs / gaussian["fwhm_time_fs"])**2),
                   grid["sample_size"] // 2, axis=1)
    edge[1] *= np.exp(0.7j)
    reports = []
    for name, original in (("initial_gaussian", field), ("200W_gaussian", strong), ("chirped_boundary", edge)):
        #基准使用原始双精度光场，误差包含FP16量化和整个图的浮点误差。
        started = time.perf_counter()
        expected = fft_reference(original, parameters, grid["sample_stride_fs"])
        reference_ms = (time.perf_counter() - started) * 1000.0
        packed = pack_field(original)
        request.infer({0: packed})
        started = time.perf_counter()
        for _ in range(iterations):
            request.infer({0: packed})
        inference_ms = (time.perf_counter() - started) * 1000.0 / iterations
        actual = unpack_field(request.get_output_tensor().data)
        relative_error = float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))
        expected_energy = float(np.sum(np.abs(expected)**2))
        energy_error = float(abs(np.sum(np.abs(actual)**2) - expected_energy) / expected_energy)
        report = {"case": name, "relative_complex_field_error": relative_error,
                  "relative_energy_error": energy_error, "numpy_fft_reference_ms": reference_ms,
                  "openvino_inference_ms": inference_ms,
                  "within_5_percent": bool(np.isfinite(relative_error) and relative_error <= 0.05 and energy_error <= 0.05)}
        reports.append(report)
        print("[SMF CHECK] " + json.dumps(report, ensure_ascii=False), flush=True)
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_DIRECTORY / "config/config.json")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--sample-size", type=int, help="仅用于独立小网格验证，不修改腔配置")
    parser.add_argument("--validate", action="store_true", help="导出后运行单根SMF的数值比较")
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--ensure", action="store_true", help="配置和导出脚本未改变时复用已有模型")
    arguments = parser.parse_args()
    config_path = arguments.config.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    settings = config["basic_config"]["SMF"]
    gaussian = config["basic_config"]["init_gauss_optical_field"]
    sample_size = arguments.sample_size if arguments.sample_size is not None else gaussian["sample_size"]
    sample_stride_fs = gaussian["sample_stride_fs"]
    if sample_size < 1:
        raise ValueError("采样数必须为正")
    if sample_stride_fs <= 0 or settings["step_length_m"] <= 0 or arguments.iterations < 1:
        raise ValueError("采样间隔、分段长度和验证迭代数必须为正")
    if arguments.sample_size is not None and arguments.output_dir is None:
        raise ValueError("小网格验证必须指定--output-dir，避免覆盖正式模型")
    output_directory = arguments.output_dir if arguments.output_dir is not None else \
        config_path.parent / settings["openvino_model_directory"]
    output_directory = output_directory.resolve()
    output_directory.mkdir(parents=True, exist_ok=True)
    exporter_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

    for element in config["elements"]:
        if element["type"] != "SMF":
            continue
        parameters = dict(element["parameters"], step_length_m=settings["step_length_m"])
        if parameters["length_m"] < 0 or parameters["gamma_per_w_m"] < 0:
            raise ValueError("光纤长度和非线性系数不能为负")
        metadata = dict(parameters, sample_size=sample_size, sample_stride_fs=sample_stride_fs,
                        precision="fp16", dispersion="fft", fft_compute_precision="fp32",
                        fft_algorithm="cooley_tukey_bluestein",
                        algorithm="symmetric_ssfm_merged_half_steps_v1", exporter_sha256=exporter_sha256)
        onnx_path = output_directory / (element["name"] + ".onnx")
        xml_path = onnx_path.with_suffix(".xml")
        report_path = xml_path.with_suffix(".json")
        files = (onnx_path, xml_path, xml_path.with_suffix(".bin"), report_path)
        if arguments.ensure and not arguments.validate and all(path.is_file() for path in files):
            try:
                cached = json.loads(report_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                cached = {}
            if all(cached.get(key) == value for key, value in metadata.items()):
                print(f"[SMF EXPORT] {element['name']}，N={sample_size}、dt={sample_stride_fs}fs，配置匹配，复用已有模型", flush=True)
                continue
        if arguments.ensure:
            print(f"[SMF EXPORT] {element['name']}模型缺失或配置变化，自动重新导出", flush=True)
        print(f"[SMF EXPORT] {element['name']}，N={sample_size}，完整FFT+Kerr，FP16模型/FP32频谱", flush=True)
        builder = SMFGraph(parameters, sample_size, sample_stride_fs)
        model, segment_count = builder.build()
        helper.set_model_props(model, {"smf": json.dumps(metadata)})
        onnx.save(model, str(onnx_path))
        print(f"[SMF EXPORT] ONNX校验通过，分段={segment_count}，正在转换OpenVINO IR", flush=True)
        converted = ov.convert_model(str(onnx_path))
        for key, value in metadata.items():
            converted.set_rt_info(str(value), ["smf", key])
        #时域和色散权重本身为FP16；保留FFT旋转因子的FP32精度，避免逐级压缩误差。
        ov.save_model(converted, str(xml_path), compress_to_fp16=False)
        #重新读取落盘模型，检查形状、接口类型和参数元数据，避免只验证内存中的模型。
        restored = ov.Core().read_model(str(xml_path))
        if list(restored.input().shape) != [1, 4, sample_size] or restored.input().element_type != ov.Type.f16:
            raise RuntimeError("落盘模型的输入形状或精度不正确")
        if list(restored.output().shape) != [1, 4, sample_size] or restored.output().element_type != ov.Type.f16:
            raise RuntimeError("落盘模型的输出形状或精度不正确")
        for key, value in metadata.items():
            if str(restored.get_rt_info(["smf", key]).value) != str(value):
                raise RuntimeError(f"落盘模型的{key}元数据不正确")
        operator_counts = {}
        for node in model.graph.node:
            operator_counts[node.op_type] = operator_counts.get(node.op_type, 0) + 1
        report = dict(metadata, segment_count=segment_count, onnx_opset=17, onnx_ir_version=9,
                      openvino_version=ov.__version__, onnx_operator_counts=operator_counts)
        if arguments.validate:
            report["validation"] = validate_model(xml_path, parameters,
                {"sample_size": sample_size, "sample_stride_fs": sample_stride_fs}, gaussian,
                settings["openvino_device"], arguments.iterations)
        xml_path.with_suffix(".json").write_text(json.dumps(report, ensure_ascii=False, indent=4) + "\n", encoding="utf-8")
        print(f"[SMF EXPORT] 已保存：{onnx_path}\n[SMF EXPORT] 已保存：{xml_path}及.bin、.json", flush=True)


if __name__ == "__main__":
    main()
