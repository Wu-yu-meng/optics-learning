"""训练默认提前返回低功率且没有明显增长的光学噪声。"""

from dataclasses import dataclass
import numpy as np


@dataclass
class NoiseEarlyRejection:
    enabled: bool = True
    min_rounds: int = 200
    check_interval: int = 100
    max_energy_pj: float = 1e-3
    max_peak_w: float = 1e-3
    max_concentration: float = 3.0
    max_energy_growth: float = 1.05

    def reject(self, records, computed_rounds):
        if not self.enabled or computed_rounds < self.min_rounds or len(records) < 2:
            return False
        a, b = records[-2:]
        values = [m[k] for m in (a, b) for k in ("energy_pj", "peak_w", "concentration")]
        if not np.isfinite(values).all():
            return False
        low = all(
            m["energy_pj"] <= self.max_energy_pj
            and m["peak_w"] <= self.max_peak_w
            and m["concentration"] <= self.max_concentration
            for m in (a, b)
        )
        return bool(low and b["energy_pj"] <= max(a["energy_pj"], 1e-30) * self.max_energy_growth)
