"""训练奖励只使用输出耦合器处的光场统计量，与 PD 波形和候选判据解耦。"""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class OpticalReward:
    """Brunton、Fu、Kutz 的 NPR 激光器控制目标 E/κ，保留原值供物理对照。"""

    reference_pj: float

    def __post_init__(self):
        if not math.isfinite(self.reference_pj) or self.reference_pj <= 0:
            raise ValueError("奖励参考能量必须为有限正数，单位为 pJ")

    def __call__(self, optical):
        energy = float(optical["energy_pj"])
        kappa = float(optical["spectral_kurtosis"])
        if not (math.isfinite(energy) and math.isfinite(kappa)) or min(energy, kappa) < 0:
            raise FloatingPointError("输出光场能量或光谱峰度异常")
        # 恒定频谱的方差为零，Boost 返回 0。该退化情形没有可用峰度。
        objective = energy / kappa if kappa > 0 else 0.0
        # 仿真中弱光到脉冲横跨多个数量级。对数压缩只改变训练奖励，原值另行记录。
        return {
            "energy_pj": energy,
            "spectral_kurtosis": kappa,
            "objective_pj": objective,
            "reward": math.log1p(objective / self.reference_pj),
        }
