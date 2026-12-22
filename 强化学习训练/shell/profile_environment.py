"""比较 65536 点光场在各项加速开关下的仿真耗时。"""

import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "build/workspace/python"))
from optics_training.tasks import read_simulation, cached_config
import optics_rl


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--config",
        type=Path,
        default=ROOT.parent / "锁模激光学习/仿真/AutomaticModeLocked/config/config.json",
    )
    p.add_argument("--compare", action="store_true", help="依次测关闭与开启性能选项，核对相同种子的PD快照")
    p.add_argument("--output", type=Path, default=ROOT / "artifacts/performance/comparison.json")
    args = p.parse_args()
    rows = []
    reference = None
    for enabled in [False, True] if args.compare else [True]:
        config = read_simulation(args.config)
        config["profiling"] = {"enabled": True, "report_interval_ms": 1e9}
        config["performance"] = {
            **config.get("performance", {}),
            "edf_noise_prefetch": enabled,
            "smf_cuda_graph": enabled,
        }
        path = cached_config(config, ROOT / "artifacts/task_cache")
        bridge = optics_rl.RLBridge(str(path))
        started = time.perf_counter()
        bridge.reset(912, True)
        bridge.step([0, 0, 0, 0], 200)
        initialization = time.perf_counter() - started
        started = time.perf_counter()
        result = bridge.step([125, 14, 242, 0], 2000)
        seconds = time.perf_counter() - started
        row = {
            "optimized": enabled,
            "rounds": result["advanced_rounds"],
            "seconds": seconds,
            "initialization_seconds": initialization,
        }
        if reference is not None:
            row.update(
                pd_bitwise_equal=bool(np.array_equal(reference, result["signal"])),
                pd_max_abs_difference=float(np.max(np.abs(reference - result["signal"]))),
            )
        reference = result["signal"].copy()
        rows.append(row)
        bridge.close()
        del bridge
        print("[Profile]", json.dumps(row), flush=True)
    report = {"runs": rows}
    if len(rows) == 2:
        report["speedup"] = rows[0]["seconds"] / rows[1]["seconds"]
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(args.output, flush=True)


if __name__ == "__main__":
    main()
