from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from smf_distill.config import read_config


class TrajectoryDataset(Dataset):
    def __init__(self, directory, split, rollout_steps):
        self.directory = Path(directory)
        self.manifest = read_config(self.directory / "manifest.json")
        self.indices = self.manifest["splits"][split]
        self.rollout_steps = rollout_steps
        if rollout_steps < 1 or rollout_steps >= self.manifest["shape"][1]:
            raise ValueError("请求的rollout_steps超过缓存的教师轨迹")
        self.trajectories = np.load(self.directory / "trajectories.npy", mmap_mode="r")
        self.parameters = np.load(self.directory / "parameters.npy", mmap_mode="r")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        index = self.indices[index]
        #只复制当前样本，mmap不将整个数据集载入内存；教师每一步都接收自己的上一输出。
        return {
            "x": torch.from_numpy(self.trajectories[index, 0].copy()),
            "y": torch.from_numpy(self.trajectories[index, 1:self.rollout_steps + 1].copy()),
            "parameters": torch.from_numpy(self.parameters[index].copy())
        }
