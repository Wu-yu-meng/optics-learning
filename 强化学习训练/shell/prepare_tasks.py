"""生成训练、验证和测试整机配置，分别为 16、4、4 组。"""

import argparse
import copy
import hashlib
import math
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from optics_training.tasks import read_simulation


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--source",
        type=Path,
        default=ROOT.parent / "锁模激光学习/仿真/AutomaticModeLocked/config/config.json",
    )
    p.add_argument("--output", type=Path, default=ROOT / "artifacts/tasks")
    p.add_argument("--seed", type=int, default=20261221)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    base = read_simulation(args.source)
    rng = np.random.default_rng(args.seed)
    tasks = []
    for index, split in enumerate(["train"] * 16 + ["validation"] * 4 + ["test"] * 4):
        config = copy.deepcopy(base)
        factors = {}
        # 保留基础设备作为 train_00，其余设备按参数范围独立采样。
        for element in config["elements"]:
            ranges = {
                "SMF": {"length_m": [0.8, 1.2], "beta2_ps2_per_km": [0.8, 1.2], "gamma_per_w_m": [0.8, 1.2]},
                "EDF": {
                    "g_0_per_m": [0.9, 1.15],
                    "saturation_energy_pj": [0.8, 1.2],
                    "gain_bandwidth_thz": [0.85, 1.15],
                },
                "OC": {"power_transmittance": [0.97, 1.01]},
            }
            for key, bounds in ranges.get(element["type"], {}).items():
                factor = 1.0 if index == 0 else float(rng.uniform(*bounds))
                element["parameters"][key] *= factor
                factors[f"{element['name']}.{key}"] = factor
        edf = next(e["parameters"] for e in config["elements"] if e["type"] == "EDF")
        oc = next(e["parameters"] for e in config["elements"] if e["type"] == "OC")
        upper_gain = (
            math.exp((edf["g_0_per_m"] + edf["time_dependent_gain_per_m"]) * edf["length_m"])
            * oc["cavity_ratio"]
            * oc["power_transmittance"]
        )
        if upper_gain <= 1:
            raise ValueError("理想偏振透射下净增益仍不足1，请重新设置任务范围")
        name = f"{split}_{index:02d}"
        (args.output / f"{name}.json").write_text(json.dumps(config, ensure_ascii=False, indent=2))
        tasks.append(
            {
                "id": name,
                "split": split,
                "config": f"{name}.json",
                "factors": factors,
                "ideal_small_signal_power_factor_upper_bound": upper_gain,
                "verification_status": "not_yet_lockability_verified",
            }
        )
    manifest = {
        "schema": 1,
        "seed": args.seed,
        "source": str(args.source.resolve()),
        "source_sha256": hashlib.sha256(args.source.read_bytes()).hexdigest(),
        "tasks": tasks,
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(args.output / "manifest.json")


if __name__ == "__main__":
    main()
