"""训练和仿真反馈共用同一套 EPC 编码、PD 归一化与搜索历史。"""

import numpy as np
from .pd import pd_statistics


def target_control(action, levels):
    """将 SAC 的绝对目标映射到数字控制码。仅在器件响应层换算物理相位。"""
    action = np.asarray(action, dtype=np.float64)
    if action.shape != (4,) or not np.all(np.abs(action) <= 1):
        raise ValueError("EPC 动作需要四个 [-1, 1] 范围内的值")
    return np.rint((action + 1) * (levels / 2)) / levels


class ObservationHistory:
    def __init__(self, bins, capacity, preprocessing, horizon, history_mode="full"):
        if history_mode not in ("full", "current"):
            raise ValueError("历史模式可选 full 或 current")
        self.bins, self.capacity = int(bins), int(capacity)
        self.preprocessing = preprocessing
        self.horizon = horizon
        self.current_only = history_mode == "current"
        self.reset()

    def reset(self):
        self.frames = np.zeros((self.capacity, self.bins * 3 + 8), dtype=np.float32)
        self.steps = 0
        self.reference = None

    def append(self, signal, control, increment):
        p = self.preprocessing
        # 用初始帧确定本次搜索的零点和尺度，让后续的幅度变化保留下来。
        # 独立单帧对照每次重新估计，不携带上一帧的统计量。
        if self.reference is None or self.current_only:
            signal, baseline, scale = pd_statistics(signal)
            self.reference = (baseline, scale or 1.0)
        baseline, scale = self.reference
        encoded = np.clip(np.arcsinh((np.asarray(signal) - baseline) / scale), -p["clip"], p["clip"])
        # 同一组采样保留均值、峰值和均方根，三个通道都来自实测电信号。
        size, extra = divmod(len(encoded), self.bins)
        if not size:
            raise ValueError("PD 采样点数小于分箱数")
        widths = np.full(self.bins, size, dtype=np.int64)
        widths[:extra] += 1
        starts = np.r_[0, np.cumsum(widths)[:-1]]
        if self.current_only:
            # 执行增量可反推上次控制码，单帧对照也要屏蔽这一条历史信息。
            increment = np.zeros_like(increment)
        frame = np.concatenate(
            [
                np.add.reduceat(encoded, starts) / widths,
                np.maximum.reduceat(encoded, starts),
                np.sqrt(np.add.reduceat(encoded**2, starts) / widths),
                np.asarray(control) * 2 - 1,
                increment,
            ]
        )
        # 第 0 帧是预热观测。无历史对照只保留当前帧，使用相同的剩余预算。
        index = 0 if self.current_only else self.steps
        if self.steps > self.horizon:
            raise RuntimeError("已用完搜索预算，请重新开始回合")
        self.frames[index] = frame
        remaining = 1 - self.steps / self.horizon
        self.steps += 1
        return {
            "history": self.frames.copy(),
            "length": np.array([index + 1], np.int64),
            "remaining": np.array([remaining], np.float32),
        }
