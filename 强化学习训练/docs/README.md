# NPR 反馈搜索训练

[训练目标](训练目标.md) · [最新结果评估](12.22训练结果评估.md) · [候选搜索对比](候选搜索对比.md) · [模型可视化](模型可视化与性能优化.md) · [提前返回测试](提前判废策略测试.md)

当前训练任务和自动接续队列均已停止。主仿真绑定双折射与 EPC 响应均随机化训练的 5000 步 v3 最佳模型，现有模型和运行记录保留。以下为现有脚本的使用说明，训练结果和待解决问题见[最新结果评估](12.22训练结果评估.md)。

当前环境为 **OpticsLaser-v3**。每步设置四通道 EPC，名义演化 2000 圈，读取一次经验 PD。训练默认启用低能噪声提前返回，最早在 200 圈结束当前动作。光场为 65536 点、间隔 5 fs。训练用 PD 前的输出光场连续打分。策略只看 PD 和 EPC 的历史及剩余预算。v1 与 v3 的特征和奖励不同，续训需使用对应版本的模型与回放。

## 快速启动

在仓库根目录运行。当前机器用 CPU 更新 SAC，SMF 继续走 TensorRT。

```bash
# 短流程检查，8 次动作，4 步一回合
build/rl-training-venv/bin/python 强化学习训练/shell/train.py \
  --profile 强化学习训练/configs/validation.json --device cpu --no-update-latest

# 正式阶段 A，1000 次动作，32 步一回合
build/rl-training-venv/bin/python 强化学习训练/shell/train.py \
  --profile 强化学习训练/configs/stage_a.json --device cpu
```

配置默认选择 CUDA。使用 CUDA 版 PyTorch 时可省略 `--device cpu`。新环境运行 `bash 强化学习训练/shell/setup.sh`。v3 添加了光谱峰度字段，使用 Boost.Math 头文件。升级后运行 `cmake --build build/workspace --target AutomaticModeLocked optics_rl -j 6`。

每次训练生成独立的 `强化学习训练/runs/日期时间/`。其中 `manifest.json` 记录实际设备、种子、协议、源码摘要和软件版本，`environment.json` 保存训练参数，`sac.yml` 保存交给 RL Zoo 的设置。加 `--prepare-only` 可以只生成运行配置。

## 任务池

经验模板和噪声库由虚拟 PD 加载。更换模板不需要重新标定奖励。

```bash
# 阶段 C 前准备整机配置
build/rl-training-venv/bin/python 强化学习训练/shell/prepare_tasks.py
```

阶段 C 的 16 组训练、4 组验证和 4 组测试配置只做了小信号增益检查，仍需评估各配置能否达到目标。

## 续训

```bash
build/rl-training-venv/bin/python 强化学习训练/shell/train.py \
  --profile 强化学习训练/configs/stage_b.json --device cpu \
  --resume 强化学习训练/runs/上一轮目录/diagnostics/latest_model.zip
```

也可以选择 `checkpoints/step_XXXXXX/latest_model.zip`。同目录要有 `metadata.json` 和 `replay_buffer.pkl`。训练使用 SB3 保存的网络、目标网络、优化器、熵系数和回放，在新回合继续。每次保留最近一个完整定期检查点，正常结束时另存最终版本。单份正式回放约 1 GB。阶段 C 将 profile 改为 `configs/stage_c.json`。续训时 `--steps` 表示新增交互次数。

## 配对评估

```bash
build/rl-training-venv/bin/python 强化学习训练/shell/evaluate.py \
  --run 强化学习训练/runs/本轮目录 --episodes 20 --split test --device cpu
```

默认比较冻结的 SAC 随机策略、全局均匀随机搜索和未训练策略。对照组使用相同的任务种子、预算和初态。用 `--budget 8` 可查看前 8 步表现，网络仍按训练时的总预算编码。需要无历史对照时，先用相同训练配置加 `--no-history` 独立训练，再在评估命令后追加以下参数。

```bash
  --modes stochastic random untrained no_history \
  --no-history-model 强化学习训练/runs/独立对照目录/diagnostics/latest_model.zip
```

首先看 `comparison-日期时间/comparison.json` 中的保持成功率、包含失败的平均步数和成功率曲线。各方法子目录保存每步记录与 PD 快照。保持失败后，通过同种子重放还原搜索状态。保持和重放分别记入 `hold_rounds`、`replay_rounds`。

要比较模型与随机搜索在完整 32 次调节中的候选数、每候选平均动作开销和 EPC 参数分散程度，使用[候选搜索对比脚本](候选搜索对比.md)。该脚本支持 v1 和 v3 模型，统一使用 PD 判据和每步 2000 圈。

## 监控与反馈

```bash
build/rl-training-venv/bin/tensorboard --logdir 强化学习训练/runs --host 127.0.0.1 --port 6006

build/rl-training-venv/bin/python 强化学习训练/shell/view_policy.py \
  --model 强化学习训练/runs/本轮目录/diagnostics/latest_model.zip
```

| TensorBoard 标签 | 读法 |
|---|---|
| `control/boundary_fraction` | 本步四通道中处于端点的比例 |
| `laser/energy_pj`、`laser/spectral_kurtosis` | 输出能量和双偏振光功率谱的 Pearson 峰度 |
| `laser/objective_pj` | 能量除以峰度，保留原始指标 |
| `laser/reward` | 每步写入回放的连续奖励，默认 log1p(原始指标 / 0.001 pJ) |
| `laser/peak_snr`、`laser/candidate` | PD 峰值相对背景的倍数、是否有候选，仅供诊断 |
| `rollout/ep_rew_mean` | 最近回合的平均累计奖励 |
| `train/actor_loss`、`train/ent_coef_loss` | SAC 带符号目标，可为负值 |
| `train/critic_loss` | 双 Q 网络的均方误差项，应非负 |
| `evaluation/success_rate` | 固定 EPC 通过保持检查的任务比例 |
| `physics/computed_rounds` | 本次动作的实际传播圈数 |

仿真窗口支持手动、随机和冻结模型反馈，见[模型反馈说明](模型可视化与性能优化.md)。反馈支持 v3 及已完成的 v1 轮次，按对应版本处理观测和动作。主仿真配置当前固定使用 `runs/sac-v3-5k-20261221-231417/diagnostics/best_model.zip`，即双随机化的 5000 步 v3 模型。

## 提前返回与加速对照

阶段 A、B、C、整夜训练和短流程检查均默认开启提前返回。环境每 100 圈检查一次，最早在 200 圈结束低能噪声样本，返回当时的 PD 和奖励，下一步从当前光场继续。训练命令加 `--no-early-rejection` 可关闭，也可将 `env.early_rejection.enabled` 设为 `false`。独立评估固定完整传播 2000 圈。日志中的 `computed_rounds` 和 `early_rejected` 分别记录实际传播圈数和是否提前返回。判废测试见[提前判废策略测试](提前判废策略测试.md)，其中同时统计提前返回与完整传播的奖励偏差。

提前返回会省略后续光场和 EDF 增益的演化，使训练中的状态转移与完整 2000 圈推理存在差异。现有影子测试只比较同次动作的候选和奖励，尚未验证这种差异对后续动作的影响。
