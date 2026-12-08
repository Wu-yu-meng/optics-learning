# TensorRT部署

SMF的完整分步傅里叶计算图使用TensorRT在CUDA:0上执行。保留原来的`fft`和`openvino`后端，配置中的传播距离、步长、色散符号、偏振变换和Kerr公式不变。

输入输出和时域计算为FP16，FFT/IFFT及频谱计算为FP32。使用TensorRT 11.5原生DFT的cuFFT插件，不使用FIR、抽头或截断频谱。每次`propagate`只上传一次输入、执行一次整根SMF推理、下载一次输出；引擎、上下文、CUDA流和缓冲区在构造时创建并复用。

在仓库根目录安装依赖、构建：

```bash
python3 锁模激光学习/仿真/AutomaticModeLocked/tools/smf_tensorrt/install_dependencies.py
cmake -S 锁模激光学习/仿真 -B build/tensorrt-check -DCMAKE_BUILD_TYPE=Release -DSMF_ENABLE_TENSORRT=ON
cmake --build build/tensorrt-check --target AutomaticModeLocked SMFTensorRTBenchmark CavityBenchmark -j 8
```

依赖放在`build/tensorrt-venv`和`build/deps/tensorrt`中，系统Python不变。安装需要下载较大的NVIDIA运行库；Python环境继承本机已有的OpenVINO，导出器复用其FFT/Kerr图生成代码。其他机器也需要可用的NVIDIA驱动，以及项目原有的OpenVINO、Eigen和OpenCV依赖。

切换`config/config.json`：

```json
"SMF": {
    "step_length_m": 0.25,
    "backend": "tensorrt",
    "openvino_model_directory": "../models/smf",
    "openvino_device": "CPU",
    "tensorrt_model_directory": "../models/smf_tensorrt"
}
```

只需修改`backend`，其他参数使用你当前的配置。启动时自动检查采样网格、物理参数、导出代码、TensorRT版本和GPU计算能力；不匹配则重建，对应文件为`smf1.onnx`、`smf1.engine`和`smf1.json`。首次构建比后续启动慢，引擎不能直接当作跨机器通用模型。

手动导出并验证：

```bash
build/tensorrt-venv/bin/python 锁模激光学习/仿真/AutomaticModeLocked/tools/smf_tensorrt/export_smf.py --validate
```

验证包含初始高斯脉冲、200W高斯脉冲和位于周期边界的啁啾脉冲，对比双精度FFT基准，记录复光场误差和能量误差。`--sample-size N --output-dir build/trt-grid-check`可验证其他长度，不改变正式配置。

C++端到端比较：

```bash
build/tensorrt-check/AutomaticModeLocked/SMFTensorRTBenchmark 锁模激光学习/仿真/AutomaticModeLocked/config/config.json 10 --openvino
```

计时包含打包、GPU上传、同步等待完整推理、下载和输出重组，排除首次引擎构建。比较时应暂停其他仿真。`profiling`开启时输出`pack`、`infer_and_transfer`、`unpack`和`total`；`infer_and_transfer`包含真实GPU完成时间。

这只加速SMF，EDF、其他器件和UI仍使用原来的CPU路径；SMF的加速倍数不等于整腔加速倍数。FP16是数值近似，多圈非线性演化可能逐渐偏离双精度轨迹，仍需检查目标动力学和网格收敛性。

## 本机65536点对比

2026-12-08，RTX 4060 Laptop GPU，Release构建，采样间隔5fs，5m SMF、0.25m分段。暂停其他仿真后预热，各测30次；SMF包含传输和转换，整腔包含`run_once`中的器件、测量、绘图和发布，不包含UI显示。

| 后端 | SMF平均耗时 | 整腔平均耗时 |
| --- | ---: | ---: |
| 原FFT | 100.2875ms | 121.1340ms |
| OpenVINO | 35.1083ms | 45.9674ms |
| TensorRT | 3.8960ms | 14.5912ms |

TensorRT相对原FFT的SMF加速25.74倍，整腔加速8.30倍；相对OpenVINO分别为9.01倍和3.15倍。初始高斯脉冲相对C++双精度基准的复光场误差0.3165%，能量误差0.0440%。200W及边界啁啾测试也通过，另验证了6000点非2次幂网格。

本次比较的配置、模型和原始日志在`build/tensorrt-comparison-65536/`。已验证65536点下UI与计算线程联动可以自动运行并退出。上述数值用于本机这组参数，不能直接外推到更大网格或其他硬件。
