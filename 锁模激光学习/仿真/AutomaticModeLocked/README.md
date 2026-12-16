需要移植的内容：
1. Kerr效应和二阶色散分段进行（完成）
2. EDF的增益带宽（完成）
3. EDF中的随机噪声（完成）
4. 加大窗口（测试发现到16192已经是勉强能接受的极限了，后续看加入其他的部分是否会导致窗不够大）
5. 拨片(测试发现不需要)
6. 可视化系统（完成了虚拟的光功率器）
7. 优化速度（暂时够用）

下一步：
1. 脉冲识别系统
2. 反馈系统（可以尝试随机、遗传、强化学习、神经网络）
3. 加入一个环境扰动的双折射矩阵，和额外噪声矩阵
4. 观察反馈系统的鲁棒性

下下步：
1. 编写实际环境中的数据读取算法
2. 移植反馈算法
3. 测试

当前框架的启动方式（在仓库根目录运行）：

```bash
./build/workspace-root/bin/AutomaticModeLocked
```

固定读取本目录中的 `config/config.json`，入口为 `int main()`，不接收命令行配置路径。Builder和UIManager分别读取同一路径，UI不持有光学腔实例。

`basic_config.initial_field_type`选择初始光场：`gauss`为原来的高斯脉冲，`noise`调用`init_noise_optical_field`从复高斯白噪声启动；省略时仍使用`gauss`。噪声的两个偏振及其实部、虚部独立抽样，总能量由`init_noise_optical_field.noise_energy_pj`指定，`random_seed`控制复现。波长、采样点数和步长沿用`init_gauss_optical_field`中的网格配置，不使用其脉宽、峰值功率或偏振角。白噪声覆盖当前采样带宽，未模拟特定ASE谱形；此初始噪声只在构造腔时生成，EDF逐圈加入的噪声仍由EDF参数控制。

启动时暂停。Space切换运行与暂停，D单步传播一圈，A对全部仪器执行AUTO，Q/Esc或关闭任意窗口终止。控制面板中的EPC滑动条会发送相位设置指令，CH1对应器件通道ID 0。

仪器由配置的 `instruments` 数组构造，`source` 指定被观测的输出端口。仪器在计算线程生成图片，UI接收整批消息后只显示每台仪器的最新一帧。AUTO在暂停时也会重绘，圈数保持不变。

目前可配置的仪器是 `VirtualOpticalPowerVisualizer`、`OpticalSpectrumAnalyzer` 和 `Oscilloscope`。

虚拟光电探测与电压显示：

`Oscilloscope` 已绑定到 `oc1-extracted`，通过 `Photodetector` 将总光功率转换为观测信号，再使用与光功率计相同的观察窗绘图。支持按钮缩放、鼠标左键平移、AUTO和RESET。原光功率仪的数值测量接口保留。

当前JSON启用`backend="empirical"`：加载`工具代码/PD经验标定/输出/model.json`，使用`200mw/锁模3`标定的响应形状和`噪声`或`噪声2`的连续噪声片段。横轴为参考半高宽倍数、纵轴为a.u.，输出未标定为真实电压；当前参考响应宽度映射到仿真中的1000fs。先按能量积分缩小观测网格，再卷积69点经验核，避免对完整fs网格做额外FFT。每圈刷新噪声，同一圈的AUTO和视图调整复用噪声。

设`backend="rc"`可恢复DET01CFC/M线性RC近似：1550nm响应度0.95A/W、50Ω负载、12V下结电容2.4pF，横轴ns、纵轴V。参数说明和固定归一化方法见[PD模型说明](docs/DET01CFC_M.md#经验观测模式)。

当前按`N*dt`求周期稳态响应，未将短光场窗口自动补成真实腔周期；图中`Repeat`表示采样窗口，扩窗显示的虚线标记重复边界。手册参数出处、转换原理、RC近似与标称带宽的区别，以及数值接口见[DET01CFC/M模型说明](docs/DET01CFC_M.md)。

虚拟光谱仪：

`OpticalSpectrumAnalyzer` 已绑定到 `oc1-extracted`，与光功率仪观察同一处光场。每圈对两个偏振的复包络分别做完整N点DFT，功率谱取两者的模平方之和。白底蓝线、灰色虚线网格；横轴为波长nm，默认纵轴为峰值归一化的功率谱密度a.u.。按A可重新调整一次纵轴，暂停时也生效。

在 `instruments` 中通过 `wavelength_min_nm`、`wavelength_max_nm` 设置显示范围，目前为1500～1600nm。`normalize=true` 每帧以完整正光频率范围的谱峰归一化，数值测量结果始终保留W/nm；设为false时，图中显示mW/nm。仪器提供 `measure(const OpticalField&)` 返回按波长递增的 `wavelength_nm`、x/y/total三行 `power_density_w_per_nm` 及原始 `frequency_step_thz`，另一个 `measure(loop_count,field)` 返回图片。

采用项目的载波 `exp(-i*omega0*t)` 约定。由于正DFT使用负指数，有符号DFT频率为 `f_DFT` 时实际光频率为 `f0-f_DFT`，波长为 `lambda=c/f`。不折叠复包络频谱，不对功率时序做FFT。奇偶点数均按实际N处理，只保留实际光频率大于0的频点；波长间隔一般不均匀。

谱密度按 `S_f=|DFT(A)|²/(N²*df)`、`S_lambda=S_f*c/lambda²` 换算，x/y分别计算后相加。积分对应的是 `N*dt` 这个FFT时间窗内的平均功率；局部窗口较短时，它不能直接当成真实整腔往返平均输出功率。没有加窗、去均值、平滑、补零或模拟真实OSA的分辨率滤波。显示压缩只保留每个像素列的首尾和极值，不改变数值频谱。开启 `profiling` 后输出FFT及密度换算、绘制和总耗时。

谱密度定义与频率/波长换算参考：[SciPy periodogram](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.periodogram.html)、[RP Photonics Encyclopedia, “Spectral Quantities”, Dr. Rüdiger Paschotta](https://www.rp-photonics.com/spectral_quantities.html)。

光功率仪的观察窗操作（运行和暂停时均可使用）：

- `Time -/+`按钮按画面中心扩大、缩小时间跨度；`Power -/+`按钮按纵轴中心扩大、缩小功率跨度。
- 在绘图区按住鼠标左键拖动波形，左右移动时间窗，上下移动功率范围；原有`T left/right`、`Y up/down`按钮改为鼠标平移。
- AUTO按钮或A根据当前时间窗重新调整功率量程，之后保持该量程；RESET按钮恢复一个完整采样窗口并重新AUTO。缩放不绑定滚轮、右键或新增快捷键。
- 时间窗最多显示64个周期，最小为两个采样间隔。超出原始窗口时，周期性重复当前光场；周期是`sample_size*sample_stride`，拼接边界用棕橙色竖向虚线标记。这是显示拼接，不代表额外的传播或历史记录。
- 顶部的峰值和`Window energy`始终取原始单个采样窗口，重复显示不会增加测量能量或影响反馈算法。

SMF的ONNX和OpenVINO快速验证：

将`basic_config.SMF.backend`设为`openvino`，整根SMF的分段FFT色散和Kerr在一次推理中完成。时域和接口使用FP16，频谱运算使用FP32。启动时自动按当前参数和采样网格检查模型，不匹配则重新导出，匹配则复用。具体命令、数值比较与精度说明见[导出工具说明](tools/smf_openvino/README.md)。设为`fft`可恢复原有计算路径。

SMF的TensorRT部署版本：

当前`basic_config.SMF.backend`设为`tensorrt`，使用RTX GPU执行整根SMF的FFT/IFFT和Kerr图；模型按配置自动构建并缓存。当前验证网格为65536点。OpenVINO版本保留。安装、编译和模型验证命令见[TensorRT部署说明](tools/smf_tensorrt/README.md)。

EDF动态增益的快速验证：

EDF现使用[CPU优化版本](tools/edf_cpu/README.md)：保留双精度与完整采样窗口，合并信号和噪声的逆FFT，缓存固定频谱、复用缓冲区，并行处理逐点计算。`profiling`开启时增加`[Timing][EDF.edf1]`分项日志。

EDF参数中的 `gain_recovery_time_s` 为无信号时的增益恢复时间，单位s；设为0或不配置时，恢复原来的逐圈饱和增益。每次 `propagate` 的仿真往返时间由实际光场窗口自动计算：`TR = 采样点数 * sample_stride_fs * 1e-15`，不再单独配置。当前65536点、步长5fs，对应327.68ps。这里将周期窗口视为完整的缩放仿真腔周期，不按光纤长度计算真实往返时间；恢复时间参数也需要按所研究的时间尺度选择。

启用时，每个EDF保存自己的增益状态g，初始为g0，等价于已预先泵浦。采用 `Tg*dg/dt = g0 - g - g*E/Esat`，E为当前输入窗口能量，Esat沿用原配置中的饱和能量。因此能量固定时，定常增益仍为 `g0/(1+E/Esat)`。每圈保持E不变，对增益做解析指数更新，本次光场使用圈内平均增益，圈末状态留给下一圈。原有增益带宽和噪声计算保留。

当前恢复时间设为5微秒，按327.68ps的仿真周期约为15259圈，用于检查增益恢复、耗尽及其与光场的耦合；这是缩短时间尺度的定性验证参数，不代表真实EDF的上能级寿命。恢复时间变化时保持Esat不变，是为了保留原定常增益关系，不能把这种消融直接当作同一真实EDF的寿命变化。需要对应实验时，应一起标定泵浦、恢复时间和饱和参数。

验证调Q需要固定EPC，观察多圈总能量与增益的演化，检查是否持续出现储能、释放和恢复；一次启动尖峰或衰减振荡不能直接判为稳定调Q。新增动态增益并不保证当前EPC设置必然产生调Q。当前窗口代表缩放的仿真周期，并非真实腔长对应的完整时间轴，不能直接据此定量比较真实连续波功率或调Q脉宽。

模型依据：Komarov等，Phys. Rev. A 72, 063811 (2005)，式（13）的增益恢复与受激耗尽方程。https://doi.org/10.1103/PhysRevA.72.063811
