"""记录提前判废决策，继续传播到 2000 圈核对结果。"""

import argparse
import csv
from dataclasses import asdict
from datetime import datetime
import json
import math
from pathlib import Path
import sys
import time
from zoneinfo import ZoneInfo
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from optics_training.env import LaserEnv
from optics_training.pd import pulse_diagnostics
from optics_training.early_rejection import NoiseEarlyRejection
from optics_training.tasks import read_simulation


def wilson(successes, total):
    if not total:
        return None
    z = 1.959963984540054
    p = successes / total
    den = 1 + z * z / total
    center = (p + z * z / (2 * total)) / den
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / den
    return [max(0.0, center - half), min(1.0, center + half)]


def summary(rows):
    rejected = [r for r in rows if r["rejected_at"] is not None]
    # 提前返回会改变连续奖励，即使两次检测都没有脉冲，也要统计打分偏差。
    errors = [abs(r["early_reward"] - r["final_reward"]) for r in rejected]
    positives = [r for r in rows if r["final_candidate"]]
    wrong = [r for r in rejected if r["final_candidate"]]
    saved = sum(r["rounds"] - (r["rejected_at"] or r["rounds"]) for r in rows)
    full_seconds = sum(r["full_seconds"] for r in rows)
    projected_seconds = sum(
        r["rejected_seconds"] if r["rejected_at"] is not None else r["full_seconds"] for r in rows
    )
    return {
        "samples": len(rows),
        "rejected": len(rejected),
        "correct_rejections": len(rejected) - len(wrong),
        "rejected_reward_mae": float(np.mean(errors)) if errors else None,
        "rejected_reward_max_error": max(errors, default=None),
        "false_rejections": len(wrong),
        "final_pulse_candidates": len(positives),
        "rejection_precision": (len(rejected) - len(wrong)) / len(rejected) if rejected else None,
        "rejection_precision_wilson_95": wilson(len(rejected) - len(wrong), len(rejected)),
        "pulse_miss_rate": len(wrong) / len(positives) if positives else None,
        "rejection_coverage": len(rejected) / len(rows) if rows else None,
        "rejections_with_later_transient_candidates": sum(r["later_candidate"] for r in rejected),
        "computed_audit_rounds": sum(r["rounds"] for r in rows),
        "estimated_saved_rounds": saved,
        "estimated_saved_round_fraction": saved / sum(r["rounds"] for r in rows) if rows else None,
        "full_seconds": full_seconds,
        "estimated_accelerated_seconds": projected_seconds,
        "estimated_speedup": full_seconds / projected_seconds if projected_seconds else None,
        "false_rejection_ids": [r["sample"] for r in wrong],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile", type=Path, default=ROOT / "configs/stage_b.json")
    p.add_argument("--episodes", type=int, default=4)
    p.add_argument("--steps-per-episode", type=int, default=6)
    p.add_argument("--seed", type=int, default=2026122300)
    p.add_argument(
        "--mode",
        choices=["random", "random-hold"],
        default="random-hold",
        help="random-hold 交替执行随机设置和保持",
    )
    p.add_argument("--fixed-phases", type=float, nargs=4, help="用已知的四通道物理相位做对照")
    p.add_argument("--optical-pulse-peak-w", type=float, default=1.0)
    p.add_argument("--optical-pulse-concentration", type=float, default=3.0)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.episodes < 1 or args.steps_per_episode < 1:
        p.error("episodes和steps-per-episode必须为正数")
    if args.fixed_phases and any(not math.isfinite(v) or not 0 <= v <= 360 for v in args.fixed_phases):
        p.error("fixed-phases必须为0至360度")
    profile = json.loads(args.profile.read_text())
    kwargs = dict(profile["env"])
    detector = NoiseEarlyRejection(**{**kwargs.pop("early_rejection", {}), "enabled": True})
    kwargs["early_rejection"] = {"enabled": False}
    kwargs["simulation_config"] = str((ROOT.parent / profile["simulation_config"]).resolve())
    kwargs["cache_directory"] = str(ROOT / "artifacts/task_cache")
    if kwargs.get("task_manifest"):
        kwargs["task_manifest"] = str((ROOT / kwargs["task_manifest"]).resolve())
    stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S")
    output = (args.output or ROOT / "runs" / f"early-rejection-audit-{stamp}").resolve()
    output.mkdir(parents=True, exist_ok=False)
    (ROOT / "artifacts/latest_early_rejection_audit.txt").write_text(str(output))
    (output / "manifest.json").write_text(
        json.dumps(
            {
                "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                "environment": kwargs,
                "detector": asdict(detector),
                "initialization_config": read_simulation(kwargs["simulation_config"]),
                "truth_definition": "final PD candidate OR (optical peak >= configured peak AND concentration >= configured concentration)",
                "protocol": "single full trajectory; detector shadow decisions never stop propagation; next action starts from the full 2000-round state",
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    rng = np.random.default_rng(args.seed)
    rows = []
    env = LaserEnv(**kwargs)
    target = np.zeros(4)
    try:
        for episode in range(args.episodes):
            _, reset_info = env.reset(seed=args.seed + episode)
            for step in range(args.steps_per_episode):
                if args.fixed_phases:
                    phases = np.asarray(args.fixed_phases)
                else:
                    if args.mode == "random" or step % 2 == 0:
                        target = np.round(rng.uniform(0, 1, 4) * env.digital_levels) / env.digital_levels
                    env.control = target.copy()
                    phases = env.response.phases(env.control)
                records = []
                trace = []
                computed = 0
                reject_at = None
                reject_seconds = None
                early_signal = None
                early_reward = None
                later_candidate = False
                started = time.perf_counter()
                while computed < env.step_rounds:
                    result = env._bridge.step(
                        phases.tolist(), min(detector.check_interval, env.step_rounds - computed)
                    )
                    computed += result["advanced_rounds"]
                    optical = {k: float(v) for k, v in result["optical_statistics"].items()}
                    pd = env._measurement(result)
                    score = pulse_diagnostics(pd["signal"], **env.diagnostics)
                    reward = env.score(optical)["reward"]
                    optical_candidate = bool(
                        optical["peak_w"] >= args.optical_pulse_peak_w
                        and optical["concentration"] >= args.optical_pulse_concentration
                    )
                    candidate = bool(score["pulse_candidate"] or optical_candidate)
                    if reject_at is not None and computed > reject_at and candidate:
                        later_candidate = True
                    records.append(optical)
                    if (
                        reject_at is None
                        and computed < env.step_rounds
                        and detector.reject(records, computed)
                    ):
                        reject_at = computed
                        reject_seconds = time.perf_counter() - started
                        early_signal = np.asarray(pd["signal"]).copy()
                        early_reward = reward
                    trace.append(
                        {
                            "round": computed,
                            **optical,
                            "reward": reward,
                            "pd_candidate": score["pulse_candidate"],
                            "optical_candidate": optical_candidate,
                            "peak_snr": score["peak_snr"],
                        }
                    )
                sample = len(rows) + 1
                row = {
                    "sample": sample,
                    "episode": episode,
                    "step": step,
                    "seed": args.seed + episode,
                    "task_id": reset_info["task"]["id"],
                    "mode": args.mode,
                    "phases_deg": phases.tolist(),
                    "rounds": computed,
                    "rejected_at": reject_at,
                    "rejected_seconds": reject_seconds,
                    "early_reward": early_reward,
                    "final_reward": reward,
                    "final_candidate": candidate,
                    "final_pd_candidate": score["pulse_candidate"],
                    "final_optical_candidate": optical_candidate,
                    "final_peak_snr": score["peak_snr"],
                    "final_optical_energy_pj": optical["energy_pj"],
                    "final_optical_peak_w": optical["peak_w"],
                    "final_optical_concentration": optical["concentration"],
                    "false_rejection": bool(reject_at is not None and candidate),
                    "later_candidate": later_candidate,
                    "full_seconds": time.perf_counter() - started,
                }
                rows.append(row)
                with (output / "samples.jsonl").open("a") as file:
                    file.write(json.dumps(row) + "\n")
                with (output / "traces.jsonl").open("a") as file:
                    file.write(json.dumps({"sample": sample, "trace": trace}) + "\n")
                if reject_at is not None or candidate:
                    np.savez_compressed(
                        output / f"sample_{sample:04d}.npz",
                        early_signal=early_signal if early_signal is not None else np.array([]),
                        final_signal=pd["signal"],
                        phases_deg=phases,
                        trace_rounds=[v["round"] for v in trace],
                    )
                report = summary(rows)
                (output / "summary.json").write_text(json.dumps(report, indent=2))
                print(
                    f"[Audit] {sample}/{args.episodes * args.steps_per_episode} rejected_at={reject_at} "
                    f"final_pulse={candidate} WRONG={row['false_rejection']} "
                    f"correct_rejections={report['correct_rejections']}/{report['rejected']} "
                    f"seconds={row['full_seconds']:.2f}",
                    flush=True,
                )
    except KeyboardInterrupt:
        print("[Audit] interrupted; completed samples retained", flush=True)
    finally:
        env.close()
    if rows:
        with (output / "samples.csv").open("w") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps(summary(rows), indent=2), flush=True)
    print(output / "summary.json", flush=True)


if __name__ == "__main__":
    main()
