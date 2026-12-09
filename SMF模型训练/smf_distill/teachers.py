"""教师接口与训练框架解耦，直接复用已部署的整根SMF模型。"""

import ctypes
import importlib.util

import numpy as np

from .config import REPOSITORY, read_config


class OpenVINOTeacher:
    def __init__(self, path, device="CPU"):
        import openvino as ov

        self.metadata = read_config(path.with_suffix(".json"))
        self.compiled = ov.Core().compile_model(str(path), device,
            {"PERFORMANCE_HINT": "LATENCY", "EXECUTION_MODE_HINT": "ACCURACY"})
        self.request = self.compiled.create_infer_request()
        self.shape = tuple(self.compiled.input().shape)

    def __call__(self, field):
        values = np.ascontiguousarray(field[None], dtype=np.float16)
        if values.shape != self.shape:
            raise ValueError(f"教师采样网格不匹配：{values.shape} != {self.shape}")
        self.request.infer({0: values})
        return self.request.get_output_tensor().data[0].astype(np.float32, copy=True)

    def close(self):
        pass


class TensorRTTeacher:
    def __init__(self, path):
        import tensorrt as trt

        #沿用现有导出工具的CUDA库加载和调用方法，不另写一套CUDA绑定。
        exporter = REPOSITORY / "锁模激光学习/仿真/AutomaticModeLocked/tools/smf_tensorrt/export_smf.py"
        spec = importlib.util.spec_from_file_location("smf_trt_exporter", exporter)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.cuda = module.CUDA()
        self.metadata = read_config(path.with_suffix(".json"))
        self.logger = trt.Logger(trt.Logger.WARNING)
        trt.init_libnvinfer_plugins(self.logger, "")
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(path.read_bytes())
        self.context = self.engine.create_execution_context()
        self.shape = tuple(self.engine.get_tensor_shape("optical_field"))
        self.output = np.empty(self.shape, dtype=np.float16)
        self.byte_count = self.output.nbytes
        self.device_input, self.device_output, self.stream = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p()
        self.cuda.call("cudaMalloc", ctypes.byref(self.device_input), self.byte_count)
        self.cuda.call("cudaMalloc", ctypes.byref(self.device_output), self.byte_count)
        self.cuda.call("cudaStreamCreate", ctypes.byref(self.stream))
        self.context.set_tensor_address("optical_field", self.device_input.value)
        self.context.set_tensor_address("propagated_field", self.device_output.value)

    def __call__(self, field):
        values = np.ascontiguousarray(field[None], dtype=np.float16)
        if values.shape != self.shape:
            raise ValueError(f"教师采样网格不匹配：{values.shape} != {self.shape}")
        self.cuda.call("cudaMemcpy", self.device_input, values.ctypes.data, self.byte_count, 1)
        if not self.context.execute_async_v3(self.stream.value):
            raise RuntimeError("SMF教师TensorRT推理失败")
        self.cuda.call("cudaStreamSynchronize", self.stream)
        self.cuda.call("cudaMemcpy", self.output.ctypes.data, self.device_output, self.byte_count, 2)
        return self.output[0].astype(np.float32, copy=True)

    def close(self):
        self.cuda.call("cudaStreamDestroy", self.stream)
        self.cuda.call("cudaFree", self.device_output)
        self.cuda.call("cudaFree", self.device_input)


def load_teacher(backend, path, device="CPU"):
    if backend == "tensorrt":
        return TensorRTTeacher(path)
    if backend == "openvino":
        return OpenVINOTeacher(path, device)
    raise ValueError("teacher.backend应为tensorrt或openvino")
