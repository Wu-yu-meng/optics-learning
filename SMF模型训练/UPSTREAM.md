# 官方源码来源及适配范围

- 仓库：https://github.com/neuraloperator/neuraloperator
- 固定标签：`2.0.0`
- 固定提交：`b307030d9b7ee530823d6a05bddb8238ba22a743`
- 原始许可证：MIT，保留在`neuraloperator/LICENSE`。
- 原始Darcy训练脚本、原始模型文件及其他官方代码均保留。

| 文件 | 与官方源码的关系 |
| --- | --- |
| `neuraloperator/scripts/train_darcy.py` | 原始训练脚本，保留不改 |
| `neuraloperator/scripts/train_smf.py` | 复制官方`train_darcy.py`后替换配置、数据加载及损失选择，保留官方训练流程 |
| `neuraloperator/config/smf_config.py` | 以官方`darcy_config.py`为底稿配置一维SMF |
| `neuraloperator/neuralop/data/datasets/smf.py` | 适配现有教师轨迹，接入官方Dataset/DataProcessor接口 |
| `neuraloperator/neuralop/training/trainer.py` | 增加可选的梯度裁剪、非有限值检查；训练复用原有自回归循环；恢复时从下一epoch开始 |
| `neuraloperator/scripts/evaluate_smf.py` | 使用官方检查点加载和`Trainer.evaluate`评估SMF测试集 |
| `neuraloperator/neuralop/training/tests/test_smf.py` | 检查数据适配、自回归梯度、梯度裁剪及异常停止 |

FNO/TFNO模型、谱卷积和官方AdamW实现均未改写。`Trainer`新增功能默认关闭，原有单步训练流程保持原状。

根目录`train.py`与`evaluate.py`仅负责进入本地官方脚本，没有自己的训练循环。

官方Git元数据保存在被忽略的`artifacts/neuraloperator.git/`，源码作为普通目录纳入当前项目，避免父仓库误把修改后的源码作为未发布的嵌套Git仓库提交。当前机器可查看与上游固定版本的差异：

```bash
git --git-dir=SMF模型训练/artifacts/neuraloperator.git diff
git --git-dir=SMF模型训练/artifacts/neuraloperator.git status --short
```

本目录`upstream_changes.patch`保存对已有官方文件的修改，新增文件按上表列出。
