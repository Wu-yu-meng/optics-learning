# DET01CFC/M 光电转换模型

对应此前实验使用的完整型号 **Thorlabs DET01CFC/M**。这里的 PD 是光电探测器，与腔内的偏振相关隔离器 `PDISO` 是两个器件。

## 参数和原理的来源

依据 Thorlabs 用户手册 **15830-D02，Rev G，2017-04-17**：

- 第4.1～4.3节，印刷页4～5：光在 InGaAs PIN 结的耗尽区被吸收，产生光电流；DET 系列采用反向偏置的光导模式。
- 第4.5～4.7节，印刷页6～7：结电容和负载共同限制响应速度，负载将光电流转换为电压；推荐50Ω同轴电缆及50Ω匹配终端。
- 第7章，印刷页12～13：具体电气规格和适用条件。

可查阅：[Thorlabs 手册全文的镜像](https://manualzz.com/doc/76263655/thorlabs-det01cfc-user-manual)、[手册第7章规格表](https://www.manualslib.com/manual/1550351/Thorlabs-Det01cfc.html?page=14)。[厂家旧版 V21 目录](https://www.thorlabs.co.jp/catalogpages/V21/1571.PDF)也列出了1.2GHz和1550nm处0.95A/W，但其部分其他规格与Rev G不同，本实现不混用这些版本。

| 数值 | 手册含义 | 程序中的使用方式 |
| --- | --- | --- |
| 0.95 A/W | 1550nm处的典型响应度 | `responsivity_a_per_w`，光功率到光电流的比例 |
| 2.4 pF | 12V反向偏置下的结电容 | `junction_capacitance_f`，计算RC时间常数 |
| 50 Ω | 推荐的匹配负载；带宽规格采用的负载条件 | `load_resistance_ohm`，也与现有实验数据中的50Ω终端一致 |
| 1.2 GHz | 12V、50Ω条件下的标称−3dB带宽 | 作为器件规格记录，不与RC近似计算值混为一谈 |
| 800～1700 nm | 器件工作波长范围 | 不表示整个范围的响应度都是0.95A/W |
| 5.5 mW | 1550nm处的连续波饱和功率 | 没有据此编造超短脉冲的饱和曲线或电压截断 |

`/M`对应公制安装孔。当前光场中心波长为1550nm，使用该处典型响应度；其他波长或宽带响应度的精确标定需要对应响应曲线或实测数据。

## 从光场到电压

光场的归一化使模平方为W，两个正交偏振的功率相加：

\[
P(t)=|A_x(t)|^2+|A_y(t)|^2,\qquad
I_{\rm photo}(t)=\mathcal R P(t).
\]

匹配负载将电流转换为电压，低频稳态增益为：

\[
V_{\rm DC}=R_L\mathcal R P_{\rm DC}=47.5\,P_{\rm DC}\quad(\mathrm{V},\ P\text{以W计}).
\]

例如1mW连续光对应47.5mV。光电探测器不直接输出光载波的电场振荡，也不会把两个正交偏振的幅度相加后再平方。

采用手册图1中电流源、结电容和外部负载的简化等效电路，得到：

\[
\tau\frac{dV}{dt}+V=R_L\mathcal R P(t),\qquad
\tau=R_L C_J=120\,\mathrm{ps}.
\]

对应一阶传递函数为：

\[
H(f)=\frac{R_L\mathcal R}{1+i2\pi f\tau}.
\]

这是**线性RC近似，不是厂家测得的完整冲激响应**。由表中R、C计算出的截止频率约1.326GHz，与标称1.2GHz并不完全相同。手册本身把RC带宽公式称为近似；代码没有为了凑出1.2GHz而改写2.4pF，也没有假定高斯响应。图中显示的是计算得到的 `RC: 1.33 GHz`。

数值上，每个光功率样本代表区间`[t_n,t_n+dt)`内恒定的输入，解析更新：

\[
\alpha=e^{-\Delta t/\tau},\quad
V_{n+1}=\alpha V_n+(1-\alpha)R_L\mathcal R P_n.
\]

数组第n项存`t_n`时刻的电压，当前区间的输入影响下一项；这是因果的时间定义。使用`expm1`计算小步长权重，避免fs步长下直接相减损失精度。计算复杂度为O(N)，无需FFT。

## 窗口边界的含义

当前实现与光场FFT一致：**把当前N点光功率按`T_window=N*dt`周期延拓，求电压的周期稳态**。第一次从零状态计算一遍得到末状态B，再以

\[
V_0=\frac{B}{1-e^{-N\Delta t/\tau}}
\]

作为周期稳态初值重新计算。不同仿真圈的测量不会被当作前后连续的采样块；暂停、AUTO或重复调用测量也不会改变电压。周期稳态满足：

\[
\langle V\rangle=R_L\mathcal R\langle P\rangle.
\]

例如65536点、5fs对应 **0.32768ns**，不是物理往返时间，也不是实验约100ns的重复周期。短窗的检测响应可能跨边界叠加，呈现较高底座。为了定量比较真实脉冲列，必须提供覆盖实际周期的光场，或另行明确窗口之外的光场；仅在显示时重复图片不能生成缺失的物理时间数据。

## 接口和使用

- `Photodetector::measure(field)`：返回 `voltage_v`、`sample_stride_s`、`start_time_s`。
- `Oscilloscope::measure(field)`：返回同样的数值测量。
- `Oscilloscope::measure(loop_count,field)`：返回图片，计算和绘图分别计时。

配置中的 `electrical_output` 观察 `oc1-extracted`，不修改光路。电压仪器与光功率仪共用 `TimeTracePlot`，支持Time/Voltage缩放按钮、左键拖动、AUTO、RESET和周期拼接边界线。AUTO只调整一次当前时间范围的纵轴。横轴ns，纵轴V；单个探测器只有一条总电压曲线。

参数在 `config/config.json` 的对应 `instruments` 项中修改。0.95A/W、2.4pF是上述手册值，50Ω是采用的负载；调整这些配置表示改变标定或等效电路，不代表厂家为任意设置都保证同一带宽。

为了测试不同响应速度，JSON还提供 `response_time_scale`，必须取正数，省略时默认为1.0。计算采用 `tau = load_resistance_ohm * junction_capacitance_f * response_time_scale`，低频增益仍为 `load_resistance_ohm * responsivity_a_per_w`。因此改变响应倍率不会改变连续光的稳态电压，但会改变窄脉冲的峰值和展宽。

| `response_time_scale` | 时间常数，使用默认R、C | 含义 |
| --- | --- | --- |
| 1.0 | 120 ps | 原来的RC近似 |
| 0.1 | 12 ps | 响应加快10倍 |
| 0.01 | 1.2 ps | 响应加快100倍 |

非1倍率是虚拟PD实验参数，不是DET01CFC/M的厂家规格；界面标题会标为`Virtual PD ... (scaled RC)`，显示带宽按实际缩放后的时间常数计算。所有参数在程序启动时经Builder读取，修改JSON后需要重启仿真。

以上RC模式用于观察**线性检测链**，未加入饱和或寄生参数，也没有噪声和DPO4104B前端模型。RC电压仍保留光场采样间隔；显示按像素保留首尾与极值，不进行物理降采样。

## 经验观测模式

当前配置启用`backend="empirical"`，使用[离线经验标定](../../../../工具代码/PD经验标定/README.md)的输出。响应形状来自`200mw/锁模3`，噪声库1来自`200mw/噪声`，库2来自`200mw/噪声2`，只使用标定集，不使用留出记录。

这是光源、探测器、电缆与示波器共同形成的经验观测响应。没有独立测得输入光脉冲，也没有标定绝对光电增益，因此输出是无量纲a.u.，不能当成DET01CFC/M的本征冲激响应或真实电压。运行时的脉冲位置和能量由当前仿真光场决定，不回放标定工具生成的脉冲幅度或位置序列。

`Oscilloscope`的`parameters`配置示例：

```json
{
    "backend": "empirical",
    "empirical_model_path": "../../../../工具代码/PD经验标定/输出/model.json",
    "empirical_fwhm_fs": 1000.0,
    "response_time_scale": 1.0,
    "energy_reference_pj": 100.0,
    "noise_bank": 1,
    "noise_multiplier": 1.0,
    "noise_seed": 20261215,
    "noise_block_samples": 4096,
    "quantize": true
}
```

| 参数 | 含义 |
| --- | --- |
| `empirical_model_path` | 相对于仿真配置文件的路径；模型引用的`.f32`噪声库相对于模型文件 |
| `empirical_fwhm_fs` | 将标定的一个参考半高宽映射到仿真中的多少fs；1000fs是当前小窗口实验的映射选择，并非实测探测器速度 |
| `response_time_scale` | 进一步缩放响应时间与噪声相关时间；小于1更快，直流增益不变 |
| `energy_reference_pj` | 固定能量归一化基准；不是实验测得的光电增益，也不按每帧峰值归一化 |
| `noise_bank` | 1或2，选择两种实测背景分布 |
| `noise_multiplier` | 在各库已标定的噪声倍率上继续缩放；0关闭噪声 |
| `noise_seed` | 固定种子；同一圈可复现，下一圈更新噪声 |
| `noise_block_samples` | 从一条记录连续抽取的块长；默认4096，块间重新选择记录与起点 |
| `quantize` | 叠加噪声后按标定的无量纲级差量化；不需要时设false |

经验模式不使用RC的响应度、电容和负载参数。切回`backend="rc"`后，经验参数不参与计算；`response_time_scale`仍作用于RC时间常数。修改配置后重启生效。

### 数值流程与归一化

先计算`P=|Ax|²+|Ay|²`。设输入周期为`T=N*dt`，标定坐标步长为`dξ`，目标观测步长为`empirical_fwhm_fs * response_time_scale * dξ`。输出点数取`M=min(N,max(1,ceil(T/目标步长)))`，实际步长为`T/M`，保留原周期。整数取整会使实际参考宽度略有变化；若目标步长比光场步长更小，分辨率仍受原始网格限制。

每个光功率样本代表其采样区间内的恒定值，按照与观测区间的重叠长度积分，得到平均功率。这样窄脉冲不会因为直接抽点而漏掉，总能量保持不变。然后在这个较粗的网格上做完整经验核的周期卷积，保留负向下冲；窗口比核短时，所有回绕项仍计入。当前核长69点，标定文件中的核长变化会自动跟随。

令峰值为1的模板为`q[j]`，`W=empirical_fwhm_fs`，采用固定参考功率：

\[
P_{\rm ref}=\frac{1000 E_{\rm ref,pJ}}{W\,d\xi\sum_j q[j]},\qquad
y=h\mathbin{*}_{\rm periodic}(P/P_{\rm ref})+n,\qquad h=q/\sum_jq[j].
\]

在倍率1、孤立窄脉冲、网格足够细的条件下，参考能量脉冲的输出峰值约为1；实际峰值受光脉宽和采样位置影响。改变响应时间倍率时保持`P_ref`不变，因此连续光输出不变，窄脉冲峰值随展宽而变化。原始幅度参考值保存在标定的`manifest.json`中，但这里不据此推算光功率到V的比例。

模板原坐标以电压峰为0，运行时把首系数作为因果卷积的起点，当前峰位于第20个采样延迟；这只是观测核的统一放置约定，不代表已标定的探测器绝对延迟。

噪声在卷积之后加入，连续抽样保留片段内部相关性，并应用库中已经标定的噪声倍率。噪声幅度固定在a.u.尺度，不额外假定它随当前光功率变化。不同圈使用不同随机片段；同一圈的重绘、AUTO和拖动使用相同片段。暂停时的视图操作不会改变测量数据。

`Photodetector::measure(field,observation_id)`返回实际观测网格；原`measure(field)`接口复用最近的观测ID，默认0。兼容保留数组名`voltage_v`，当`Measurement.normalized=true`时其单位为a.u.；`sample_stride_s`和`start_time_s`仍保存映射后的时间元数据。数值调用者应使用返回的网格，而不是假设点数与光场相同。

界面横轴为参考半高宽的倍数，纵轴a.u.；AUTO会保留负向下冲和基线噪声。仍然按当前`N*dt`周期延拓，缩放拼接时连噪声也重复当前记录，不会因此补出真实腔长时间尺度的动力学。
