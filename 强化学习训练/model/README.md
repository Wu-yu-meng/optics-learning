# 最佳模型归档

收录现有各轮训练保存的 `best_model.zip`。每个模型目录包含推理需要的版本、归一化和仿真配置，并附来源与原验证结果。

| 模型 | 接口版本 | 最佳检查点步数 | 原验证 PD 保持通过率 | 原验证平均搜索步数 | 文件 |
|---|---|---:|---:|---:|---|
| 双随机化 | OpticsLaser-v3 | 5000 | 100%（5 个任务） | 19.2 | [best_model.zip](sac-v3-5k-20261221-231417/best_model.zip) |
| 固定 EPC 响应 | OpticsLaser-v3 | 1000 | 100%（5 个任务） | 10.4 | [best_model.zip](sac-v3-5k-fixed-epc-20261221-231931/best_model.zip) |
| 固定双折射 | OpticsLaser-v3 | 1000 | 100%（5 个任务） | 14.8 | [best_model.zip](sac-v3-5k-fixed-birefringence-20261222-093100/best_model.zip) |
| 原阶段 A（v1，全固定） | OpticsLaser-v1 | 1000 | 40%（5 个任务） | 22.8 | [best_model.zip](stage-a-20261221-173644/best_model.zip) |

表中指标来自各模型原有验证环境。`evaluation.json` 保存对应检查点的验证报告，`model_info.json` 记录来源、检查点步数和文件摘要，`training_manifest.json` 保存原训练配置。

加载指定归档模型，在仓库根目录运行：

```bash
build/rl-training-venv/bin/python 强化学习训练/shell/view_policy.py \
  --model 强化学习训练/model/sac-v3-5k-20261221-231417/best_model.zip
```

各子目录的 `environment.json` 指向归档内的 `simulation_config.json`。旧版 v1 另保留同轮次 `sac.yml`，用于识别其历史编码与增量动作。

模型使用仓库中的推理代码和经验 PD 数据。原始训练目录与主仿真的模型绑定保持原样。
