# EDF TensorRT 后端

EDF 作为独立器件执行一次 TensorRT 推理，输入输出沿用现有 `OpticalField`。每个 EDF 自己持有光场缓冲区和动态增益状态，可以在 EDF 与 SMF 之间插入其他器件。

计算图使用 TensorRT V3 自定义插件：CUB 前缀扫描计算逐点增益耗尽与恢复，cuFFT 计算整个采样窗口的频域增益。窗口长度和采样间隔保持配置值。跨圈增益以显式输入输出传递，恢复初态和噪声重置仍通过原有 `EDF::reset()` 完成。

光场及 FFT 使用 FP32，增益系数、前缀扫描和跨圈增益使用 FP64。TensorRT 的 INT64 状态包保存增益的原始双精度字节、随机种子、传播圈计数、目标噪声能量和噪声生成方式。方程保持原样，FP32 光场和并行运算会产生浮点差异，长程非线性传播的波形轨迹可能不同。

ASE 噪声默认由 NVIDIA cuRAND Philox 在 GPU 上生成，与动态增益一起执行在同一个 TensorRT 图中。每个频点使用独立子序列，每圈使用下一组高斯样本，随后按原高斯谱形加权，并用 CUB 归约按双偏振整窗能量归一化。GPU 模式不启动 CPU 噪声预生成线程，也不上传噪声数组。

更换随机数生成器后，具体随机样本与旧 CPU 版本不同；高斯分布、带宽和每圈总噪声能量的定义保持一致。相同种子及 reset/动作序列可重复。设置 `gpu_noise: false` 可继续使用原 CPU MT19937 随机序列。

## 配置

`basic_config` 中加入以下设置，主配置已启用：

```json
"EDF": {
    "backend": "tensorrt",
    "gpu_noise": true,
    "tensorrt_model_directory": "../models/edf_tensorrt"
}
```

设置 `"backend": "cpu"` 使用原实现。没有 `basic_config.EDF` 的旧配置继续使用 CPU。单个 EDF 的 `parameters.backend`、`parameters.gpu_noise` 可以覆盖全局设置。

EDF 的全部增益、恢复、带宽和噪声参数继续在器件的 `parameters` 中设置。修改增益、噪声带宽或采样网格后，启动时自动重新导出对应引擎。噪声能量和种子的改变不需要重新构建引擎。训练配置缓存会为不同的 EDF 增益及带宽参数分配独立模型目录。

## 构建与导出

在仓库根目录运行。依赖安装使用 NVIDIA 官方 CUDA 12.9.1 分发包，安装在 `build/deps/edf-cuda`，复用已有 TensorRT Python 环境。

```bash
python3 锁模激光学习/仿真/AutomaticModeLocked/tools/edf_tensorrt/install_dependencies.py
cmake -S 锁模激光学习/仿真 -B build/workspace -DEDF_ENABLE_TENSORRT=ON
cmake --build build/workspace --target AutomaticModeLocked optics_rl -j 6
```

插件当前编译目标为本机 RTX 4060 的 SM89。构建生成 `build/workspace/AutomaticModeLocked/libedf_trt_plugin.so`，仿真和训练桥接库会自动加载。部署时需要保留这个插件及 TensorRT、CUDA、cuFFT 运行库。

正常启动仿真会自动检查、导出 EDF 引擎，也可手动运行：

```bash
build/tensorrt-venv/bin/python \
  锁模激光学习/仿真/AutomaticModeLocked/tools/edf_tensorrt/export_edf.py --ensure
```

## EDF 数值验证

65536 点、5 fs 采样。包含窗口末尾与下一圈开头的强脉冲、零输入恢复，以及开启和关闭 ASE 的连续 32 次传播。

| 指标 | 结果 |
|---|---:|
| 最大单次复光场相对误差 | 3.29×10⁻⁷ |
| 动态增益状态相对误差（以小信号动态增益为尺度） | 1.04×10⁻¹¹ |

上述逐点数值对照使用 `gpu_noise: false`，让 CPU 与 TensorRT 消耗相同噪声样本。

GPU Philox 噪声另外验证了 32 帧：每圈能量相对误差最大为 1.68×10⁻⁷；去除谱形后的样本均值 0.00051、方差 1.00036、峰度 2.9969。两频段的实际功率比与目标谱形之比为 1.00011。相同种子重复得到相同数组，不同种子产生不同样本，关闭噪声后输出精确为零。

性能及验证记录放在 `强化学习训练/artifacts/performance/edf_tensorrt_20261222/`。

## GPU 噪声提速

同一次整腔对比中，2000 圈从 CPU 噪声预生成的 7.383 秒降为 GPU Philox 的 5.432 秒，提速 1.36 倍。GPU 模式下 EDF 整体约 0.58 ms/圈，噪声等待接近零。主配置已设置 `basic_config.EDF.gpu_noise: true`，重启仿真生效。
