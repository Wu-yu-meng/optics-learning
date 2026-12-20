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

强化学习通信：消息已按 `communication/ui`、`communication/cavity`、`communication/rl` 分开。新增 `RLBridge` 和可选Python扩展，提供请求驱动的reset、四通道step和close；奖励和SAC训练仍由训练环境负责。配置、编译及调用方法见[强化学习通信说明](docs/RL通信.md)。原UI入口保持不变。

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

人工圆周增益均衡器：

这类人工器件的头文件统一放在 `include/optical_element/artificial/`，源文件放在 `src/optical_element/artificial/`。

配置中已加入 `gain_balancer1`，类型为 `CircularGainBalancer`，连接在EDF和OC之间。这是人工反馈实验器件，使用单个原始采样窗口映射一个完整圆周，不复制光场、不扩大传播窗口。

令 `P[j]=|Ax[j]|²+|Ay[j]|²`、`theta[j]=2*pi*j/N`，计算归一化能量重心 `Z=sum(P[j]*exp(i*theta[j]))/sum(P[j])`。使用 `h[j]=-strength*Re(Z*exp(-i*theta[j]))`，两个偏振的场振幅均乘 `exp(h[j]/2)`，随后整体乘 `sqrt(Ein/Eout)` 保持输入总能量。重心所在一侧受到抑制，对侧得到放大，作用幅度随重心偏移增大；局部相位、偏振方向和采样网格保持不变。圆周坐标按N缓存，每次传播只做逐点运算，不增加FFT。

`parameters.enabled` 控制是否启用，`strength` 是每次传播的无量纲调节强度。正值越大，单次调节越强；设 `enabled=false` 或 `strength=0` 时完全直通，可直接做消融，其余器件参数不变。全零光场保持为零。

该器件调整已有光场的能量分布，不直接重排脉冲位置，也不会在严格为零的位置生成光。圆周重心只是能量分布的一阶特征：等能量的对径脉冲簇和连续光都可能重心居中，因此不能把重心居中视为等间隔锁模，也不保证所有初始分布的重心都会严格向圆心移动。需结合脉冲位置与能量的演化判断效果。

随机双折射扰动器：

`RandomBirefringence` 放在上述 `artificial` 目录中，配置名称为 `birefringence1`，连接在EPC之后、SMF之前。初始使用单位矩阵，主轴角度和相位差均为0，不施加扰动；首次点击随机化按钮后才生成并应用扰动。`parameters.enabled=false` 时始终完全直通且按钮禁用；当前为true，允许手动随机化。

构造时只初始化独立的 `random_seed`，不消耗随机序列。调用 `randomize()` 时分别均匀抽取主轴角度 `orientation_deg` 和相位差 `delta_phase_deg`，范围由 `orientation_min_deg`、`orientation_max_deg` 和 `delta_phase_min_deg`、`delta_phase_max_deg` 指定，单位均为deg。当前范围分别为 `[0,180)` 和 `[0,360)`，种子为20261217。同一种子、同一范围可复现相同的随机序列；范围上下限相等时固定为该值。范围需满足下限不大于上限。

矩阵为 `B=T.transpose()*diag(exp(-i*delta/2),exp(i*delta/2))*T`，其中 `T=[[cos(theta),sin(theta)],[-sin(theta),cos(theta)]]`。相位差沿用EPC的 `fi(y)-fi(x)` 约定，并去掉共同的整体相位。它是无损、与频率无关的线性延迟器：所有时间采样共用一个矩阵，保持逐点总功率与总能量，不增加FFT；没有加入偏振相关损耗、偏振模色散或SMF内部的分布式双折射，也不是对所有酉矩阵做均匀采样。

`propagate()` 不抽样，因此扰动保持固定，直到主动随机化。EPC滑动条所在的控制窗口中，每个扰动器提供一个 `Randomize 器件名` 按钮；每次鼠标左键点击发送一条指令，由计算线程在两圈之间执行一次 `randomize()`。按钮右侧的 `Axis` 和 `Phase` 显示计算线程确认的主轴角度和相位差，启动时也会同步初始参数。暂停时可点击，光场在下一次传播时使用新矩阵，不会因点击而额外运行一圈。`enabled=false` 的器件按钮变灰，不发送随机化指令。

后续训练时，可在每次搜索回合开始调用 `randomize()` 生成下一组扰动，整个回合内保持不变；`randomize(seed)` 重设随机种子并生成一组扰动。通过 `orientation_deg()`、`delta_phase_deg()` 和 `jones_matrix()` 可记录当前参数和矩阵。器件操作均由计算线程执行，尚未加入强化学习调度。

SMF的ONNX和OpenVINO快速验证：

将`basic_config.SMF.backend`设为`openvino`，整根SMF的分段FFT色散和Kerr在一次推理中完成。时域和接口使用FP16，频谱运算使用FP32。启动时自动按当前参数和采样网格检查模型，不匹配则重新导出，匹配则复用。具体命令、数值比较与精度说明见[导出工具说明](tools/smf_openvino/README.md)。设为`fft`可恢复原有计算路径。

SMF的TensorRT部署版本：

当前`basic_config.SMF.backend`设为`tensorrt`，使用RTX GPU执行整根SMF的FFT/IFFT和Kerr图；模型按配置自动构建并缓存。当前验证网格为65536点。OpenVINO版本保留。安装、编译和模型验证命令见[TensorRT部署说明](tools/smf_tensorrt/README.md)。

EDF的GDR增益模型：

EDF现使用[CPU优化版本](tools/edf_cpu/README.md)：保留双精度与完整采样窗口，合并信号和噪声的逆FFT，缓存固定频谱、复用缓冲区，并行处理逐点计算。`profiling`开启时增加`[Timing][EDF.edf1]`分项日志。

增益部分依据Korobko等的 [Gain Depletion and Recovery as a Key Mechanism of Long-Range Pulse Interactions in Soliton Fiber Laser](https://doi.org/10.1109/JLT.2024.3405072)，采用附录式(1A)、(2A)、(4A)及基线修正：

\[
E=\sum_j (|A_x[j]|^2+|A_y[j]|^2)\Delta t,\qquad g=g_0e^{-E/E_g},
\]

\[
\frac{dg_{\rm TD}}{dt}=\frac{g_{{\rm TD}0}-g_{\rm TD}}{\tau_g}-\frac{g_{\rm TD}P(t)}{E_g},
\qquad g'=g-\frac12\max_t g_{\rm TD}(t).
\]

先按时间顺序计算GDR，将场振幅乘以 `exp(gTD平均值*L/2)`，再对完整窗口做FFT，将频谱乘以 `exp(g'*L*(1-(f/B)^2)/2)`。每个采样间隔内视功率恒定，解析积分求增益末态和间隔平均值，不识别或分类脉冲、连续光和噪声。两个偏振共享由总功率决定的增益。`gain_bandwidth_thz` 在本模型中表示式(1A)的尺度 `B=Ωg/(2π)`，不再是原高斯谱的半高全宽；抛物线增益系数谱的半高全宽为 `sqrt(2)*B`，`|f|>B` 时产生衰减，未裁剪为0。噪声仍使用独立的高斯带宽，添加在本次增益之后。

`time_dependent_gain_per_m` 是未饱和的 `gTD0`，`gain_recovery_time_s` 是其无光恢复时间。任一设为0即可关闭GDR，但指数饱和律和抛物线带宽仍保留。每个EDF初始化 `gTD=gTD0`，随后保存逐点更新的末态：上一圈末尾的强脉冲会降低下一圈开头的增益。每次传播只推进 `TR=N*Δt`，不再加一段暗恢复时间，也不单独配置往返时间。当前65536点、步长5fs，对应327.68ps。原来的逐圈平均慢增益方程已移除；`reset_noise()` 只复位随机数，不复位增益状态。

增益数值按原配置的放大量和半饱和工作点对齐，避免直接换成论文较高的小信号增益：

| 参数 | 原配置 | 当前配置与依据 |
| --- | --- | --- |
| `g_0_per_m`、`length_m` | 0.4、1.0 | 保持不变；未饱和中心功率增益为 `exp(0.4)=1.4918`，场振幅增益为 `exp(0.2)` |
| `saturation_energy_pj` | 1000，使用 `g0/(1+E/Esat)` | `1000/ln(2)=1442.695`；关闭GDR时，在 `E=1000 pJ` 两模型均有 `g=g0/2` |
| `gain_bandwidth_thz` | 高斯谱半高全宽4 | 抛物线尺度 `4/sqrt(2)=2.828427`，保持增益系数谱半高全宽4THz |
| `time_dependent_gain_per_m` | 无 | 0.032，即 `0.08*g0`；比例取自论文图3(b)的显式设置，图5未单独重述此参数 |
| `gain_recovery_time_s` | 5ns | 250ns；按当前窗口相对论文四脉冲窗口655.36ps的1/2比例，缩放论文500ns，保持 `τg/TR≈763` |

这种对齐只保持小信号增益、一个饱和工作点和增益系数谱半高全宽，并不使两套模型处处等价。论文的 `g-gm/2` 也不保证任意波形下的平均增益完全不变。论文原值为 `g0=1.5 m^-1`、EDF长2m、`Eg=k*75 pJ`、`Ωg/(2π)=10.5THz`、`τg=500ns`；没有把这些值整体替换进现有腔。固定泵浦实验中应保持 `Eg` 固定，不按运行中检测到的脉冲数自动修改。

这里只移植论文的增益机制，保留现有EDF的集总传播：用入口光场计算整段增益，先施加时域GDR、再施加频域增益，是一次算子分裂近似；没有逐距离更新 `E(z)`，也没有加入EDF内部的Kerr和色散。论文没有指定这两个增益算子的数值先后次序。其余器件、偏振模型、光路、初始光场和噪声强度均未改动，因此这不是论文整腔复现。论文图5是在合适偏振设置下经过约20000圈形成等间隔排列；加入GDR不保证当前设置立即形成谐波锁模。250ns是缩放仿真参数，不代表真实EDF寿命，也不能据此直接定量预测真实调Q时间。
