"""在相同的仿真任务上比较冻结策略、全局随机搜索和独立训练的对照策略。"""

import argparse
import json
from pathlib import Path
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from stable_baselines3 import SAC
from optics_training.evaluation import evaluate_search
from optics_training.protocol import protocol, verify_model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--model", type=Path, help="默认使用diagnostics/latest_model.zip")
    p.add_argument("--split", choices=["validation", "test"], default="test")
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--seed", type=int, default=2026122200)
    p.add_argument("--budget", type=int)
    p.add_argument("--no-history-model", type=Path, help="用 --no-history 独立训练的对照模型")
    p.add_argument("--modes", nargs="+", default=["stochastic", "random", "untrained"])
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    kwargs = json.loads((args.run / "evaluation_environment.json").read_text())
    if args.budget is None:
        args.budget = kwargs["episode_steps"]
    if "no_history" in args.modes and not args.no_history_model:
        p.error("no_history 需要 --no-history-model 独立训练的模型")
    kwargs["early_rejection"] = {"enabled": False}
    if kwargs.get("task_manifest"):
        kwargs["task_split"] = args.split
    timestamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S")
    output = args.output or args.run / f"comparison-{timestamp}"
    output.mkdir(parents=True, exist_ok=False)
    seeds = [args.seed + i for i in range(args.episodes)]
    summaries = {}
    for mode in args.modes:
        if mode not in ("random", "untrained", "no_history", "stochastic", "deterministic"):
            p.error(f"不支持的mode: {mode}")
        settings = dict(kwargs)
        model = None
        if mode != "random":
            manifest = json.loads((args.run / "manifest.json").read_text())
            path = (
                Path(manifest.get("initial_policy_source", args.run / "diagnostics/initial_model.zip"))
                if mode == "untrained"
                else (args.model or args.run / "diagnostics/latest_model.zip")
            )
            if mode == "no_history":
                path = args.no_history_model
                settings["history_mode"] = "current"
            verify_model(path, protocol(settings))
            model = SAC.load(path, device=args.device)
        summaries[mode] = evaluate_search(
            model, settings, seeds, budget=args.budget, mode=mode, output=output / mode
        )
        del model
    (output / "comparison.json").write_text(json.dumps(summaries, ensure_ascii=False, indent=2))
    print(output / "comparison.json")


if __name__ == "__main__":
    main()
