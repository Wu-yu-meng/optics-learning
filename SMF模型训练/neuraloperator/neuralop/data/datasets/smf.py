"""读取现有SMF教师轨迹，通过官方Dataset/DataProcessor接口接入训练。"""

import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from neuralop.data.transforms.data_processors import DefaultDataProcessor


class SMFDataset(Dataset):
    def __init__(self, directory, split, steps=1, all_windows=True, limit=0):
        directory = Path(directory).expanduser().resolve()
        self.manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        self.trajectories = np.load(directory / "trajectories.npy", mmap_mode="r")
        self.parameters = np.load(directory / "parameters.npy", mmap_mode="r")
        available_steps = self.manifest["shape"][1] - 1
        if steps < 1 or steps > available_steps:
            raise ValueError(f"SMF轨迹只有{available_steps}步，无法读取{steps}步")
        indices = self.manifest["splits"][split]
        if limit:
            indices = indices[:limit]
        starts = range(available_steps - steps + 1) if all_windows else [0]
        self.windows = [(index, start) for index in indices for start in starts]
        self.steps = steps

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        trajectory, start = self.windows[index]
        return {
            "x": torch.from_numpy(self.trajectories[trajectory, start].copy()),
            "y": torch.from_numpy(self.trajectories[trajectory, start + 1:start + self.steps + 1].copy()),
            "parameters": torch.from_numpy(self.parameters[trajectory].copy()),
        }


class SMFDataProcessor(DefaultDataProcessor):
    def __init__(self, power_scale_w, parameter_scales):
        super().__init__()
        self.amplitude_scale = math.sqrt(power_scale_w)
        self.parameter_scales = torch.tensor(parameter_scales, dtype=torch.float32)

    def to(self, device):
        super().to(device)
        self.parameter_scales = self.parameter_scales.to(device)
        return self

    def preprocess(self, sample, step=0):
        if step == 0:
            self.field = sample["x"].to(self.device)
            self.sequence = sample["y"].to(self.device)
            self.parameters = sample["parameters"].to(self.device)
        if step >= self.sequence.shape[1]:
            return None
        conditions = (self.parameters / self.parameter_scales)[..., None].expand(-1, -1, self.field.shape[-1])
        return {
            "x": torch.cat((self.field / self.amplitude_scale, conditions), dim=1),
            "y": self.sequence[:, step],
        }

    def postprocess(self, output, sample, step=0):
        output = output * self.amplitude_scale
        #训练时保留计算图；官方自回归循环下一步直接读取学生自己的输出。
        self.field = output
        return output, sample


def load_smf(directory, batch_size, train_steps=1, rollout_steps=4,
             n_train=0, n_validation=0, power_scale_w=25.0,
             parameter_scales=(0.013, 5.0, 21.7, 5.0), num_workers=0):
    train = SMFDataset(directory, "train", train_steps, limit=n_train)
    validation = SMFDataset(directory, "validation", train_steps, limit=n_validation)
    rollout = SMFDataset(directory, "validation", rollout_steps, all_windows=False, limit=n_validation)
    kwargs = dict(batch_size=batch_size, num_workers=num_workers)
    train_loader = DataLoader(train, shuffle=True, **kwargs)
    test_loaders = {
        "validation": DataLoader(validation, shuffle=False, **kwargs),
        "rollout": DataLoader(rollout, shuffle=False, **kwargs),
    }
    processor = SMFDataProcessor(power_scale_w, parameter_scales)
    return train_loader, test_loaders, processor
