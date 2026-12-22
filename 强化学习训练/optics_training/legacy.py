"""已完成的 v1 模型使用原观测和增量动作，仅用于冻结推理。"""

import numpy as np
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class LegacyHistoryGRUExtractor(BaseFeaturesExtractor):
    """保留 v1 的 264→128 编码和 GRU 参数名，以原样加载已有权重。"""

    def __init__(self, observation_space, hidden_size=128):
        super().__init__(observation_space, features_dim=hidden_size)
        self.frame_encoder = nn.Sequential(
            nn.Linear(observation_space["history"].shape[-1], hidden_size), nn.ReLU()
        )
        self.gru = nn.GRU(hidden_size, hidden_size, batch_first=True)

    def forward(self, observations):
        frames = self.frame_encoder(observations["history"])
        lengths = observations["length"].reshape(-1).long().clamp(1, frames.shape[1]).cpu()
        packed = pack_padded_sequence(frames, lengths, batch_first=True, enforce_sorted=False)
        _, hidden = self.gru(packed)
        return hidden[-1]


class LegacyObservationHistory:
    """v1 每帧包含 128 组均值、128 组最大值、4 路控制值和 4 路执行增量。"""

    def __init__(self, bins, capacity, preprocessing):
        self.bins, self.capacity = int(bins), int(capacity)
        self.preprocessing = preprocessing
        self.reset()

    def reset(self):
        self.frames = np.zeros((self.capacity, self.bins * 2 + 8), dtype=np.float32)
        self.count = 0

    def append(self, signal, control, increment):
        p = self.preprocessing
        # 使用该轮保存的固定背景和尺度，保持训练时的幅值含义。
        encoded = np.clip(
            np.arcsinh((np.asarray(signal, dtype=np.float64) - p["background"]) / p["scale"]),
            -p["clip"],
            p["clip"],
        )
        groups = np.array_split(encoded, self.bins)
        frame = np.concatenate(
            [
                [group.mean() for group in groups],
                [group.max() for group in groups],
                np.asarray(control) * 2 - 1,
                increment,
            ]
        )
        self.frames[self.count] = frame
        self.count += 1
        return {"history": self.frames.copy(), "length": np.array([self.count], np.int64)}


def increment_control(control, action, levels):
    """复现 v1 的增量、边界裁剪和量化顺序，保证测试的是原训练策略。"""
    return np.rint(np.clip(np.asarray(control) + action, 0, 1) * levels) / levels
