# SMF：基于NeuralOperator官方源码训练

已直接克隆[NeuralOperator官方仓库](https://github.com/neuraloperator/neuraloperator)，固定在`2.0.0`，在本地官方源码上适配SMF。训练入口以官方`scripts/train_darcy.py`为底稿，模型使用原始FNO/TFNO，优化器、损失、训练循环和检查点沿用官方实现。

当前训练器和模型都从`SMF模型训练/neuraloperator/`加载，不再使用旧版自定义乘性物理修正。修改范围见[UPSTREAM.md](UPSTREAM.md)。

## 现在开始训练

以下命令均在项目根目录`/home/ray/learning/optics`执行。当前训练环境已安装成官方源码的editable模式。

你已经生成了数据，因此可以直接执行：

```bash
build/smf-training-venv/bin/python SMF模型训练/train.py
```

日志会显示实际源码路径：

```text
[SMF] framework source: .../SMF模型训练/neuraloperator/neuralop/__init__.py
```

默认训练1000个epoch，余弦调度周期1000，学习率`1e-4`，梯度范数裁剪为`1.0`。遇到非有限损失或梯度会停止，不继续用NaN更新参数。

默认只进行单步训练，同时报告单步和四步验证误差。四步验证使用学生自己的输出反复推理，不用教师输出替代下一步输入。

## 配置在哪里

| 配置 | 位置 | 用途 |
| --- | --- | --- |
| 教师及数据生成 | `configs/default.json` | TensorRT/OpenVINO、采样网格、光场分布、数据条数 |
| 官方模型与训练 | `neuraloperator/config/smf_config.py` | FNO/TFNO、层数、模式数、学习率、epoch、保存路径 |

训练使用官方zencfg的命令行覆盖方式，例如：

```bash
build/smf-training-venv/bin/python SMF模型训练/train.py \
    --opt.n_epochs 50 \
    --opt.scheduler_T_max 50 \
    --opt.learning_rate 0.0001 \
    --model.hidden_channels 16
```

`--model.n_modes '[4096]'`设置一维模型的模式数。不要使用旧的`train.py --config configs/default.json`；现在JSON只配置教师和数据生成。

当前默认值：TFNO、4层、16个隐藏通道、65536个模式。采样点数直接读取数据集；已有数据为65536点、5 fs间隔，即327.68 ps窗口，不是100 ns窗口。

## 数据如何复用

当前数据集为`artifacts/dataset_1000/`，包含1000条训练轨迹、100条验证轨迹和100条独立测试轨迹，每条保存初始光场及4次SMF传播结果，FP32轨迹约占5.86 GiB。随机种子为43；旧数据`artifacts/dataset/`及其生成配置`configs/dataset_160.json`保留。需要修改教师或数据分布时运行：

```bash
python3 SMF模型训练/prepare_data.py
```

数据生成沿用原来的TensorRT/OpenVINO教师接口，仍只包含SMF，不连接实验设备。配置未改变时直接复用数据，覆盖已有数据需要显式添加`--overwrite`。

数据中的四个通道是`ReX, ImX, ReY, ImY`，振幅单位sqrt(W)。训练适配器把它们和四个固定尺度归一化的光纤参数通道一起交给官方模型，再把四个输出通道换回物理振幅。

单步训练使用每条教师轨迹的所有相邻帧对。1000条、每条4步的训练轨迹因此对应4000个训练样本；100条验证轨迹对应400个单步验证样本和100条四步验证轨迹。训练、验证、测试按完整初始轨迹分开。

损失使用官方`LpLoss`，对四个实通道和时间联合计算复光场相对L2误差。它不对偏振通道求导，也不严格约束能量守恒；当前先建立官方原始模型基线。

## 保存、评估和恢复

默认结果保存在`SMF模型训练/runs/official/single/`，与旧实验目录分开：

- `best_model_state_dict.pt`、`best_model_metadata.pkl`：官方模型检查点。
- `optimizer.pt`、`scheduler.pt`、`manifest.pt`：官方训练状态。
- `config.json`、`dataset.json`：本次训练配置和数据集标识。
- `training_results.json`：最后一轮训练及验证指标。

评估独立测试集：

```bash
build/smf-training-venv/bin/python SMF模型训练/evaluate.py \
    --checkpoint SMF模型训练/runs/official/single
```

结果保存在该目录的`evaluation.json`。`steps_4_l2`表示前4步的平均相对误差，不是仅第4步误差。

恢复训练：

```bash
build/smf-training-venv/bin/python SMF模型训练/train.py \
    --opt.resume_from_dir /home/ray/learning/optics/SMF模型训练/runs/official/single \
    --opt.n_epochs 50 \
    --opt.scheduler_T_max 50
```

`n_epochs`表示计划训练的总epoch数。恢复时沿用检查点中的调度器状态；若要重新设置学习率和调度周期，使用`--opt.init_from`只加载模型权重，并另选保存目录。

## 单步稳定后再训练多步

先从单步最佳权重开始两步训练：

```bash
build/smf-training-venv/bin/python SMF模型训练/train.py \
    --opt.init_from /home/ray/learning/optics/SMF模型训练/runs/official/single \
    --opt.autoregressive_steps 2 \
    --opt.learning_rate 0.00001 \
    --opt.save_dir /home/ray/learning/optics/SMF模型训练/runs/official/two_steps
```

两步稳定后，把`init_from`指向`two_steps`，`autoregressive_steps`改为4，`save_dir`改为另一个目录。多步训练直接复用官方自回归循环，并保留各步之间的梯度，没有另写训练器子类或训练循环。

反复通过SMF代表连续传播更长距离，不代表激光腔往返。模型训练完成后仍需要检查长时间误差、能量误差和实际推理速度，才能评估是否适合替换仿真中的SMF。

## 环境与测试

重新配置环境时，在项目根目录执行：

```bash
python3 -m venv build/smf-training-venv
build/smf-training-venv/bin/python -m pip install 'torch==2.5.1' --index-url https://download.pytorch.org/whl/cu124
build/smf-training-venv/bin/python -m pip install -r SMF模型训练/requirements.txt
build/smf-training-venv/bin/python -m pip install -e ./SMF模型训练/neuraloperator
```

运行SMF适配测试及官方训练器测试：

```bash
OMP_NUM_THREADS=2 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
    build/smf-training-venv/bin/python -m pytest \
    SMF模型训练/neuraloperator/neuralop/training/tests/test_smf.py \
    SMF模型训练/neuraloperator/neuralop/training/tests/test_trainer.py \
    -k 'not incremental' -q
```

这里排除的官方incremental测试会下载Darcy外部数据；其余训练器测试及新增SMF测试均可本地执行。

旧版代码在`legacy/`，旧权重仍在原来的`runs/tfno/`等目录。旧模型结构与官方原始模型不同，旧权重不能直接加载到新模型；如需评估旧权重，使用`legacy/evaluate.py`。
