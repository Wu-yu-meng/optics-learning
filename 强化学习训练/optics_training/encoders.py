"""使用 SB3 特征接口，按回放记录中的有效历史重算 GRU 状态。"""

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class HistoryGRUExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space, hidden_size=128):
        super().__init__(observation_space, features_dim=hidden_size + 1)
        self.frame_encoder = nn.Sequential(
            nn.Linear(observation_space["history"].shape[-1], hidden_size), nn.ReLU()
        )
        self.gru = nn.GRU(hidden_size, hidden_size, batch_first=True)

    def forward(self, observations):
        frames = self.frame_encoder(observations["history"])
        lengths = observations["length"].reshape(-1).long().clamp(1, frames.shape[1]).cpu()
        packed = pack_padded_sequence(frames, lengths, batch_first=True, enforce_sorted=False)
        _, hidden = self.gru(packed)
        # 直接传入当前剩余预算，避免让 GRU 从波形推断还有几次调节机会。
        return torch.cat((hidden[-1], observations["remaining"]), dim=1)
