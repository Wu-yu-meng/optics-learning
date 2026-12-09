# SMF教师—学生蒸馏

只学习一根SMF的传播算子，不包含EDF、激光腔反馈、示波器或EPC设备控制。教师直接使用现有的TensorRT引擎或OpenVINO IR。训练是有监督蒸馏，不是强化学习。

采用开源实现：

- [PyTorch](https://pytorch.org/)：自动微分、AdamW、数据加载和CUDA。
- [NeuralOperator 2.0.0](https://github.com/neuraloperator/neuraloperator)：官方一维FNO/TFNO及`neuralop.training.Trainer`。TFNO是张量分解形式的FNO。
- 复用项目已有的`tools/smf_tensorrt/export_smf.py`、`tools/smf_openvino/export_smf.py`导出教师，不重写SSFM教师。

本目录添加的是复光场适配、训练样本、物理基线、损失和自回归封装。不会修改仿真配置、生产模型或C++仿真代码。

## 环境

以下命令在项目根目录`/home/ray/learning/optics`执行。使用独立训练环境，不向原TensorRT/OpenVINO环境安装训练依赖。

```bash
python3 -m venv build/smf-training-venv
build/smf-training-venv/bin/python -m pip install 'torch==2.5.1' --index-url https://download.pytorch.org/whl/cu124
build/smf-training-venv/bin/python -m pip install -r SMF模型训练/requirements.txt
```

教师生成在`teacher.python`对应的原部署环境中运行，训练环境无需安装TensorRT或OpenVINO。已有环境如下：

| 教师 | `backend` | `python` |
| --- | --- | --- |
| TensorRT | `tensorrt` | `../build/tensorrt-venv/bin/python` |
| OpenVINO | `openvino` | `../build/smf-export-venv/bin/python` |

所有JSON中的相对路径都以本目录`SMF模型训练`为基准，与终端当前目录无关。

## 先验证流程

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 build/smf-training-venv/bin/python -m pytest SMF模型训练/tests -q
python3 SMF模型训练/prepare_data.py --config SMF模型训练/configs/smoke.json
build/smf-training-venv/bin/python SMF模型训练/train.py --config SMF模型训练/configs/smoke.json
build/smf-training-venv/bin/python SMF模型训练/evaluate.py --checkpoint SMF模型训练/runs/smoke/rollout
```

`smoke.json`用1024点、20个独立初始场、两步轨迹和四个训练epoch检查完整链路，不能用于判断模型已经学会真实工作范围。

## 正式训练入口

```bash
python3 SMF模型训练/prepare_data.py --config SMF模型训练/configs/default.json
build/smf-training-venv/bin/python SMF模型训练/train.py --config SMF模型训练/configs/default.json
build/smf-training-venv/bin/python SMF模型训练/evaluate.py --checkpoint SMF模型训练/runs/tfno/rollout
```

默认先训练20个epoch的单步传播，再训练30个epoch的四步传播；两个阶段沿用同一学生和优化器。每阶段按验证集综合损失保存最佳权重，下一阶段从该权重开始。

恢复某阶段时，`epochs`表示该阶段计划的总epoch数：

```bash
build/smf-training-venv/bin/python SMF模型训练/train.py --config SMF模型训练/configs/default.json --resume SMF模型训练/runs/tfno/rollout
```

## 教师和采样网格

`simulation_config`和`element_name`确定原SMF的`gamma_per_w_m`、`length_m`、`beta2_ps2_per_km`及教师分步长度。默认读到当前SMF参数后，为训练导出独立模型。

**训练默认网格是65536点、5 fs，即327.68 ps窗口。** 这用于先建立基线，不是100 ns模型，也不会改变正在使用的腔仿真窗口。完整100 ns、5 fs需要约2000万点，训练内存依然是独立问题；FNO没有自动解决大窗口的内存消耗。

把`teacher.sample_size`和`sample_stride_fs`改为需要的训练网格即可。教师与学生始终使用相同的完整N点序列，不截短教师FFT，不使用抽头卷积代替教师色散。

默认`model_path=null`，调用已有导出脚本，把模型放进数据集的`teachers/`子目录。也可以指定已有`.engine`或`.xml`：其旁边必须有对应`.json`元数据，并且光纤参数、N、dt与训练配置一致，否则报错。

切换OpenVINO时修改`backend`、`python`，并为`data.directory`设置另一个目录。配置不变时复用已有数据；需要覆盖数据时，显式使用`prepare_data.py --overwrite`。

## 学生的物理结构

每一步的输入输出都是`[B,4,N]`的FP32实数张量，通道顺序为`ReX, ImX, ReY, ImY`，振幅单位是sqrt(W)。保留双偏振的相位，不只拟合光强。

学生由“一段对称SSFM基线 + 官方FNO/TFNO残差”组成：

\[
A_{base}=D_{L/2}K_LD_{L/2}A,\qquad
A_{student}=A_{base}\odot[1+s(A,p)F_\theta(A,p)].
\]

色散用完整FFT和`exp(+i beta2 L Omega²/2)`，Kerr沿用现有SMF的圆偏振基SPM/XPM公式。网络学习粗分段与细分段教师之间的无量纲复修正系数，乘在物理基线上，避免网络偏置直接产生整窗背景。修正尺度含`gamma*L*peak_power`及归一化的`beta2*L`；`gamma=0`、`L=0`或`beta2=0`时修正为零，退化到对应的物理传播；弱场修正随功率减小，零输入保持为零。输出层初始化为零，使未训练的学生从物理基线开始。

`p=[gamma_per_w_m,length_m,beta2_ps2_per_km,sample_stride_fs]`按固定尺度归一化后作为四个常数通道输入。光场也只用固定功率尺度归一化，不把每个样本都归一化为相同峰值，保留Kerr对绝对功率的依赖。

`teacher.parameter_sets`默认只有`[{}]`，因此默认只训练当前这一组光纤参数。需要多参数模型时，可写成：

```json
"parameter_sets": [
    {},
    {"gamma_per_w_m": 0.01, "length_m": 4.0, "beta2_ps2_per_km": -18.0},
    {"gamma_per_w_m": 0.016, "length_m": 6.0, "beta2_ps2_per_km": -25.0}
]
```

每组都导出自己的教师，样本轮流使用各组参数。需要足够多、覆盖目标范围的参数组才适合检验参数泛化；仅添加参数输入不等于已经学会任意光纤。改变教师分步长度属于改变数值精度，不是新增物理参数。

FNO仍使用FFT。此学生不是无FFT模型，也不保证比TensorRT教师更快。TFNO减少权重数量，不等于同等幅度的延迟下降。先用误差和实测延迟选择宽度、层数、模式数，再考虑部署。

FNO的`n_modes`是**学习分支保留的频谱模式数**，不是教师或物理色散的FFT长度。对这里的实通道实现，最后一维大约保留`n_modes/2+1`个rFFT系数。扩窗会减小频率步长，同样模式数覆盖的物理带宽也会变小，因此不能只扩大N就假定模型仍然准确。

## 数据与多步训练

随机初始场包括高斯、sech、多脉冲、带限复噪声和带弱起伏的连续背景；随机功率、宽度、啁啾、时间位置和偏振。脉冲可跨周期边界。该分布是验证起点，不保证覆盖真实腔内所有光场，后续应加入腔仿真实际状态。

教师和学生分别沿自己的输出迭代：

\[
A^T_{k+1}=T(A^T_k,p),\qquad A^S_{k+1}=S_\theta(A^S_k,p).
\]

教师不参与反向传播。学生多步之间保留计算图，损失对各步平均，包含：

1. 双偏振复光场的归一化平方误差，保留相位约束。
2. 学生输出相对于输入的能量守恒误差。
3. 学生与教师光谱功率的归一化平方误差。

一般参数下能量守恒是软约束，不是严格保证；代码没有用强制能量归一化掩盖误差。教师时域/接口为FP16，频谱为FP32，也含数值误差。

反复通过同一根5 m SMF对应10 m、15 m等传播距离，**不是激光腔连续往返**。长期腔内稳定性仍需以后把学生放入腔中独立验证。

数据以`.npy`内存映射保存，按样本读取。训练、验证、测试按独立初始场划分，不将同一轨迹相邻帧拆到不同集合。

默认160条、每条初始场加4步、65536点、四个FP32通道，轨迹文件约0.78 GiB。扩大窗口、样本数和轨迹长度前应估算磁盘和训练显存。

## 结果

- `artifacts/dataset/manifest.json`：种子、网格、参数、划分、教师元数据及调用耗时。
- `runs/tfno/single/`和`rollout/`：官方Trainer检查点、优化器与调度器状态。
- `evaluation.json`：独立测试集每一步的复光场误差、95分位误差、光谱误差、能量误差和粗SSFM基线误差。

评估脚本中的学生耗时在设备上预热后同步计时；教师生成耗时包含传输与首次调用，两者口径不同，不能直接相除宣称加速比。当前提供训练与验证，不自动替换C++中的SMF，也不自动导出已训练学生到TensorRT/OpenVINO。
