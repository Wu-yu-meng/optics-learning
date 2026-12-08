# CPU EDF优化与对照

EDF仍使用CPU双精度和完整N点FFT，SMF后端、光路和配置参数不变。

- 噪声在频域用Parseval关系归一化后，加到已经施加增益的信号频谱上，只做一次逆FFT。每圈从3次变换降为2次；新增噪声仍不经过本次增益。
- 缓存增益系数谱和噪声幅度谱，采样点数或采样间隔变化时刷新。
- 复用两行连续的OpenCV复数缓冲区，频谱计算直接在其中完成。仅在入口、出口与Eigen光场转换，入口同时计算输入能量。
- 固定种子的MT19937-64引擎按原顺序串行推进，Marsaglia高斯变换的log/sqrt、频谱加权和噪声叠加在CPU并行。当前libstdc++下保持原normal_distribution的抽样次序。
- 缓存和计算均保留双精度。CPU任务的4096列分块只用于并行调度，不是FFT窗口分块。

`profiling.enabled`开启时，Builder将现有配置传给EDF，输出`[Timing][EDF.edf1]`。包含缓存准备、输入转换与能量、增益更新、正FFT、增益频谱、高斯随机数、噪声整形与能量、噪声归一化与叠加、逆FFT、输出转换和总耗时。首次调用包含缓存生成，后续自动复用。

纯EDF对照，不运行SMF或实验设备：

```bash
cmake --build build/workspace --target EDFBenchmark -j 8
build/workspace/AutomaticModeLocked/EDFBenchmark 锁模激光学习/仿真/AutomaticModeLocked/config/config.json 10
```

`EDFReference`是优化前的实现，仅编译进对照程序，不参与光学腔运行。对照覆盖静态/动态增益、噪声开/关、奇数点网格、采样数及采样间隔变化、连续20次传播、噪声总能量和种子重置。

本机2026-12-08、Release构建、524288点、原配置参数、预热后10次对照：

| 实现 | 每次EDF传播平均耗时 |
| --- | ---: |
| 原实现 | 89.9307ms |
| CPU优化后 | 42.7600ms |

加速约2.10倍，该组最大复光场相对误差约4.0e-16；全部小网格对照最大约1.04e-15。噪声独立输入测试的总能量为1e-6pJ，重置后输出一致。这是单模块测试结果，不是整腔加速倍数。
