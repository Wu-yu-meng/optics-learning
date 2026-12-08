# SMF的ONNX与OpenVINO快速验证

`export_smf.py`读取当前`config/config.json`，为每个SMF器件生成同名的`.onnx`、`.xml`、`.bin`和参数报告`.json`。不需要训练数据。ONNX输入和输出均为FP16的`[1,4,N]`，通道顺序为Re(X)、Im(X)、Re(Y)、Im(Y)，振幅单位仍为sqrt(W)。

模型内部为合并半步后的对称分步传播：每次色散使用完整FFT、频域相位乘法和完整IFFT，Kerr沿用当前UV圆偏振公式。没有短卷积核和抽头数。两个偏振的色散相同，因此XY与UV的变换只在整根SMF首尾各做一次。C++只在构造时编译模型，之后每次`propagate()`调用一次`infer()`完成整根SMF。

## 自动准备模型

启动仿真时Builder会自动执行导出脚本的`--ensure`模式：模型文件缺失，或者SMF参数、分段长度、采样数、采样步长、导出脚本发生变化时，重新生成ONNX和OpenVINO IR；全部匹配则复用已有文件。修改EPC相位、输入脉冲幅度等不影响SMF传播算子的设置，不会触发重新导出。

检查只在启动时执行一次，之后每圈只调用推理，不重复导出和编译。运行期间不热切换光场网格，修改配置后重新启动即可。`SMFBenchmark`也会先自动准备模型。

CMake优先选择仓库`build/smf-export-venv/bin/python3`，也可通过`-DSMF_EXPORT_PYTHON=/路径/python3`指定已有的Python环境。环境需能够导入NumPy、ONNX和OpenVINO。

## 手动导出

以下命令在仓库根目录执行。当前机器的OpenVINO安装在系统Python中，导出依赖放在独立环境：

```bash
python3 -m venv --system-site-packages build/smf-export-venv
build/smf-export-venv/bin/python -m pip install -r "锁模激光学习/仿真/AutomaticModeLocked/tools/smf_openvino/requirements.txt"
build/smf-export-venv/bin/python "锁模激光学习/仿真/AutomaticModeLocked/tools/smf_openvino/export_smf.py"
```

默认输出到`AutomaticModeLocked/models/smf/`。物理参数、采样数、采样步长和分段长度固化在模型中，修改后会在下次启动时自动重新导出。C++仍检查实际模型参数和光场网格，不会静默使用不匹配的模型。手动执行脚本不加`--ensure`会强制导出；加上后仅在需要时导出。

## 编译和运行

```bash
cmake -S "锁模激光学习/仿真" -B build/workspace -DCMAKE_BUILD_TYPE=Release
cmake --build build/workspace --target AutomaticModeLocked -j 4
./build/workspace/AutomaticModeLocked/AutomaticModeLocked
```

`basic_config.SMF.backend`设为`openvino`使用新路径，设为`fft`恢复原路径。`openvino_model_directory`相对于配置文件所在目录，`openvino_device`默认使用`CPU`。修改后重新启动程序。

## 数值和耗时比较

先用小网格验证，不覆盖正式模型：

```bash
build/smf-export-venv/bin/python "锁模激光学习/仿真/AutomaticModeLocked/tools/smf_openvino/export_smf.py" --sample-size 4096 --output-dir build/smf-openvino-check --validate --iterations 3
```

正式网格的验证直接去掉`--sample-size`和`--output-dir`，保留`--validate`。验证只执行单根SMF，不启动腔、UI或实验设备。比较初始高斯、200W高斯，以及带啁啾和不同偏振相位的跨边界脉冲，打印复光场相对L2误差、能量相对误差和预热后的推理耗时。耗时包含OpenVINO输入复制，不包含Python打包和输出重组；NumPy FFT的耗时只能作为参考，不能等同于原C++的耗时。`within_5_percent`仅表示这些单次传播误差均不超过5%，不能据此确认多圈锁模动力学一致。

实际C++路径的对比使用`SMFBenchmark`，参数为预热后的计时次数，默认1次。读取当前配置和初始光场，包含数据打包、推理与输出重组，只执行单根SMF，不启动UI或实验设备：

```bash
cmake --build build/workspace --target SMFBenchmark -j 4
./build/workspace/AutomaticModeLocked/SMFBenchmark 3
```

## 整圈分项测速

配置根节点可添加`"profiling": {"enabled": true}`，输出每圈的器件传播、光场缓存、仪器图片生成、消息发布和反馈耗时。SMF还会单独输出输入打包、推理、输出重组的时间。未配置时不输出计时日志。

`CavityBenchmark`直接执行真实的`run_once()`，包含器件计算、测量、画图和消息发布，不创建UI或连接实验设备；首圈预热，后续统计逐圈演化。以下命令使用独立构建目录，避免替换正在运行的程序：

```bash
cmake -S "锁模激光学习/仿真" -B build/cavity-profile -DCMAKE_BUILD_TYPE=Release
cmake --build build/cavity-profile --target CavityBenchmark AutomaticModeLocked -j 4
./build/cavity-profile/AutomaticModeLocked/CavityBenchmark "锁模激光学习/仿真/AutomaticModeLocked/config/config.json" 3 --render-fixtures
```

`--render-fixtures`另测高斯、密集噪声和单采样点尖峰的绘图耗时，并检查尖峰仍然显示。这些压力测试数据不注入腔内。整圈测试不包含Qt显示窗口的耗时，不能直接视为GUI端到端帧率。

163,840点实测发现，原光功率图绘制全部采样点：高斯图约66ms，密集噪声图约806ms，而数值功率测量不足1ms。已改为每个像素列保留首尾和最小、最大值，并按原始采样先后连接，每条曲线最多约4524个绘图点。光场、数值测量、峰值、能量和反馈仍使用完整数据。

同一绘图压力测试中，高斯图约4ms，密集噪声图约45ms，单采样点尖峰检查通过。新启动配置的计算线程整圈平均由约226ms降到167ms，其中SMF约122–149ms、EDF约24–31ms。这是预热后3圈与独立绘图数据的测量，不是对运行多圈后的某一张真实GUI画面的逐项还原。

## 数值精度

FFT最后一维的两个实数表示复数，保留所有N个频率点，逆变换包含1/N归一化。二阶色散使用`exp(i*beta2*distance*Omega^2/2)`，频率编号和周期边界与原C++实现一致，不截断频带，不改变采样网格。

OpenVINO 2024.4的CPU实现对非2次幂长度使用直接DFT，当前2,038,400点直接调用会有极大的计算和内存开销。因此图内使用Cooley-Tukey混合基FFT分解：2次幂子变换调用原生`DFT`算子，小基数变换使用固定矩阵乘法及旋转因子，大素数使用Bluestein算法。它们均计算完整的原N点DFT，不是缩窗、补零近似或可学习滤波器。报告列出ONNX算子数量。

模型接口、时域光场、Kerr张量和频域相位权重使用FP16。FFT、频谱乘法和IFFT在图内显式使用FP32，避免大窗口FFT累加后超出FP16范围；FFT旋转因子也保留FP32，保存IR时不对其额外压缩，已有FP16权重不变。IFFT后再转回FP16。因此这是FP16部署的混合精度模型，不是所有运算都强制使用FP16。实际算子精度由OpenVINO设备实现决定：不支持原生FP16计算的CPU还可以把其他内部运算提升为FP32。和原双精度FFT方法相比，仍有FP16量化与浮点舍入误差，需结合单次传播及多圈演化评估。

依据：[OpenVINO ONNX转换](https://docs.openvino.ai/2024/openvino-workflow/model-preparation/convert-model-onnx.html)、[FP16模型保存](https://docs.openvino.ai/2024/api/ie_python_api/_autosummary/openvino.save_model.html)、[CPU精度支持](https://docs.openvino.ai/2024/openvino-workflow/running-inference/inference-devices-and-modes/cpu-device.html)。

非2次幂长度的处理依据：[OpenVINO 2024.4 CPU DFT实现](https://github.com/openvinotoolkit/openvino/blob/2024.4.0/src/plugins/intel_cpu/src/nodes/dft.cpp)。

## 首次大窗口验证结果

首次验证使用2,038,400点、5fs采样间隔、5m光纤和0.25m分段。CPU上预热后计时1次，使用当时配置中的初始高斯光场，C++端到端单根SMF结果如下；不包含EDF和UI，不等于整腔帧率。

| 项目 | 结果 |
| --- | --- |
| 原C++ FFT路径 | 10463.605 ms |
| OpenVINO FFT与Kerr图 | 5769.6132 ms |
| 本次耗时比 | 1.81357倍 |
| 相对双精度基准的复光场L2误差 | 0.2816991% |
| 相对双精度基准的能量误差 | 0.0227148% |

另检查了1、7、13、32、63、128、257、637、1000、4095点的独立FFT与IFFT，包含混合基和Bluestein路径，FP32结果相对NumPy的误差均小于2e-7。4096点和637点的小网格还比较了高斯、200W高斯及带啁啾的跨边界脉冲。以上结果验证单次传播，不代表所有输入或多圈动力学的误差上界。
