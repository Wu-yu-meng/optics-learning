"""Use upstream checkpoints, DataProcessor and autoregressive evaluation on SMF test data."""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from neuralop import LpLoss, Trainer
from neuralop.models import FNO, TFNO
from neuralop.data.datasets.smf import SMFDataset, SMFDataProcessor


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
parser.add_argument("--steps", type=int)
arguments = parser.parse_args()
configuration = json.loads((arguments.checkpoint / "config.json").read_text())
saved_data = json.loads((arguments.checkpoint / "dataset.json").read_text())
torch.set_num_threads(configuration["cpu_threads"])
steps = arguments.steps or configuration["data"]["rollout_steps"]
dataset = SMFDataset(saved_data["directory"], "test", steps, all_windows=False)
if dataset.manifest["fingerprint"] != saved_data["fingerprint"]:
    raise ValueError("检查点对应的数据集已被替换")
model_class = {"fno": FNO, "tfno": TFNO}[configuration["model"]["model_arch"]]
model = model_class.from_checkpoint(arguments.checkpoint, "best_model", map_location=arguments.device)
processor = SMFDataProcessor(configuration["data"]["power_scale_w"], configuration["data"]["parameter_scales"])
trainer = Trainer(model=model, n_epochs=0, device=arguments.device, data_processor=processor, check_finite=True)
loader = DataLoader(dataset, batch_size=1)
report = {}
for horizon in range(1, steps + 1):
    result = trainer.evaluate({"l2": LpLoss(d=2, p=2)}, loader,
                              log_prefix=f"steps_{horizon}", mode="autoregression", max_steps=horizon)
    report.update({key: float(value) for key, value in result.items()})
report["test_trajectories"] = len(dataset)
report["note"] = "steps_n_l2是前n步复光场相对L2误差的平均；模型为官方原始FNO/TFNO"
(arguments.checkpoint / "evaluation.json").write_text(json.dumps(report, ensure_ascii=False, indent=4) + "\n")
print(json.dumps(report, ensure_ascii=False, indent=4))
