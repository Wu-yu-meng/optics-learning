"""每回合完整搜索 32 次，比较模型与随机搜索的候选开销及 EPC 参数分散程度。"""

import argparse
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
import time
from zoneinfo import ZoneInfo

import numpy as np
import torch
from scipy.stats import circvar

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "build/workspace/python"))
from optics_training.controller import PolicyController
from optics_training.observations import target_control
from optics_training.pd import pulse_diagnostics
from optics_training.protocol import inference_protocol
from optics_training.tasks import cached_config, read_simulation
import optics_rl


def parameter_dispersion(phases):
    """相位按 360 度取模，联合距离采用四通道最短角距离的均方根。"""
    values = np.asarray(phases, dtype=np.float64).reshape(-1, 4)
    canonical = np.mod(np.round(np.mod(values, 360), 8), 360)
    unique = np.unique(canonical, axis=0)

    def mean_distance(points):
        if len(points) < 2:
            return None
        total, count = 0.0, 0
        # 分段累计成对距离，避免构造大规模样本的 N×N×4 数组。
        for i in range(len(points) - 1):
            delta = np.abs(points[i + 1 :] - points[i])
            delta = np.minimum(delta, 360 - delta)
            distances = np.sqrt(np.mean(delta**2, axis=1))
            total += float(distances.sum())
            count += len(distances)
        return total / count

    return {
        "unique_settings": len(unique),
        "mean_pairwise_periodic_rms_deg": mean_distance(canonical),
        "unique_mean_pairwise_periodic_rms_deg": mean_distance(unique),
        "unique_circular_variance_per_channel": (
            np.clip(circvar(unique, high=360, low=0, axis=0), 0, 1).tolist() if len(unique) >= 2 else None
        ),
    }


def summarize(episodes, budget):
    """全部搜索动作进入开销分子，未命中回合也计入，重复参数另外统计。"""
    result = {"budget": budget, "methods": {}}
    for method in dict.fromkeys(row["method"] for row in episodes):
        rows = [row for row in episodes if row["method"] == method]
        if not rows:
            continue
        hits = [row["first_candidate_step"] for row in rows if row["success"]]
        total_steps = sum(row["search_steps"] for row in rows)
        total_hits = sum(row["candidate_hits"] for row in rows)
        unique_hits = sum(row["dispersion"]["unique_settings"] for row in rows)
        phases = [point for row in rows for point in row["candidate_phases_deg"]]
        within_distances = [
            row["dispersion"]["unique_mean_pairwise_periodic_rms_deg"]
            for row in rows
            if row["dispersion"]["unique_mean_pairwise_periodic_rms_deg"] is not None
        ]
        cumulative = np.zeros(budget, dtype=np.float64)
        for row in rows:
            cumulative += np.cumsum(np.isin(np.arange(1, budget + 1), row["candidate_steps"]))
        result["methods"][method] = {
            "episodes": len(rows),
            "successes": len(hits),
            "failures": len(rows) - len(hits),
            "success_rate": len(hits) / len(rows),
            "mean_steps_success": float(np.mean(hits)) if hits else None,
            "median_steps_success": float(np.median(hits)) if hits else None,
            "mean_first_steps_capped": float(
                np.mean([row["first_candidate_step"] if row["success"] else budget for row in rows])
            ),
            "total_search_steps": total_steps,
            "candidate_hits": total_hits,
            "candidate_hit_rate": total_hits / total_steps,
            "mean_candidates_per_episode": total_hits / len(rows),
            "actions_per_candidate_hit": total_steps / total_hits if total_hits else None,
            "sum_episode_unique_settings": unique_hits,
            "actions_per_episode_unique_setting": total_steps / unique_hits if unique_hits else None,
            "pooled_parameter_dispersion": parameter_dispersion(phases),
            "mean_episode_unique_pairwise_rms_deg": (
                float(np.mean(within_distances)) if within_distances else None
            ),
            "episodes_with_at_least_two_unique_candidates": len(within_distances),
            "mean_search_seconds": float(np.mean([row["search_seconds"] for row in rows])),
            "mean_cumulative_candidates": (cumulative / len(rows)).tolist(),
            "success_curve": [sum(step <= k for step in hits) / len(rows) for k in range(budget + 1)],
        }
    return result


def plot_results(output, episodes, summary):
    """输出候选累计数量和六种两通道参数投影，原始四维参数保存在 CSV。"""
    from itertools import combinations
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.sans-serif": ["Noto Sans CJK JP", "DejaVu Sans"], "axes.unicode_minus": False})
    colors = {"model": "#2776b5", "random": "#dc7d28"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for method, values in summary["methods"].items():
        axes[0].plot(
            np.arange(1, summary["budget"] + 1),
            values["mean_cumulative_candidates"],
            label=method,
            color=colors[method],
        )
        axes[1].plot(
            np.arange(summary["budget"] + 1), values["success_curve"], label=method, color=colors[method]
        )
    axes[0].set(title="完整预算内的平均累计候选数", xlabel="搜索动作数", ylabel="每回合平均候选命中数")
    axes[1].set(title="至少找到一个候选的回合比例", xlabel="搜索动作数", ylabel="回合比例", ylim=(0, 1.05))
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend()
    fig.savefig(output / "search_progress.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(12, 7), layout="constrained")
    for method in ("model", "random"):
        points = (
            np.asarray(
                [
                    point
                    for row in episodes
                    if row["method"] == method
                    for point in row["candidate_phases_deg"]
                ]
            ).reshape(-1, 4)
            % 360
        )
        for ax, (i, j) in zip(axes.flat, combinations(range(4), 2)):
            ax.scatter(points[:, i], points[:, j], s=22, alpha=0.5, label=method, color=colors[method])
            ax.set(
                xlabel=f"CH{i + 1} 相位（度）", ylabel=f"CH{j + 1} 相位（度）", xlim=(-5, 365), ylim=(-5, 365)
            )
            ax.set_xticks([0, 90, 180, 270, 360])
            ax.set_yticks([0, 90, 180, 270, 360])
    for ax in axes.flat:
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    fig.suptitle("候选命中时的 EPC 参数投影（0°与 360°为同一相位）")
    fig.savefig(output / "candidate_parameters.png", dpi=160)
    plt.close(fig)


def search(bridge, controller, method, seed, budget, warmup, initial_phases, randomize, writer, file):
    # 两种方法按同一种子重置光场、EDF、PD 和双折射，从同一组 EPC 开始。
    started = time.perf_counter()
    bridge.reset(seed, randomize)
    measurement = bridge.step(initial_phases.tolist(), warmup)
    initial_digest = hashlib.sha256(np.asarray(measurement["signal"]).tobytes()).hexdigest()
    initialization_seconds = time.perf_counter() - started
    phases = initial_phases.copy()
    controller.reset()
    torch.manual_seed(seed)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 893]))
    diagnostics = controller.diagnostics
    metrics = pulse_diagnostics(measurement["signal"], **diagnostics)
    initial_candidate = metrics["pulse_candidate"]
    candidate_steps, candidate_phases = [], []
    started = time.perf_counter()

    for step in range(1, budget + 1):
        action_started = time.perf_counter()
        if method == "model":
            decision = controller.infer(measurement["signal"], phases.tolist())
            if decision["done"]:
                raise RuntimeError("模型已耗尽动作预算")
            phases = np.asarray(decision["phases_deg"])
        else:
            # 与全局随机搜索相同，独立均匀抽取四通道的绝对目标。
            phases = 360 * target_control(rng.uniform(-1, 1, 4), controller.levels)

        # 只在本次参数实际传播 2000 圈后判定，避开 UI 日志的前后动作错位。
        measurement = bridge.step(phases.tolist(), 2000)
        metrics = pulse_diagnostics(measurement["signal"], **diagnostics)
        success = metrics["pulse_candidate"]
        if success:
            candidate_steps.append(step)
            candidate_phases.append(phases.tolist())
        writer.writerow(
            {
                "method": method,
                "seed": seed,
                "step": step,
                "candidate": int(success),
                "peak_snr": metrics["peak_snr"],
                "pulse_count": metrics["pulse_count"],
                "loop_count": measurement["loop_count"],
                "computed_rounds": measurement["advanced_rounds"],
                "step_seconds": time.perf_counter() - action_started,
                **{f"ch{i + 1}_deg": float(v) for i, v in enumerate(phases)},
            }
        )
        file.flush()
        print(
            f"[Candidate] {method} seed={seed} step={step}/{budget} "
            f"candidate={success} hits={len(candidate_steps)} peak_snr={metrics['peak_snr']:.2f}",
            flush=True,
        )

    dispersion = parameter_dispersion(candidate_phases)
    return {
        "method": method,
        "seed": seed,
        "success": bool(candidate_steps),
        "initial_candidate": bool(initial_candidate),
        "first_candidate_step": candidate_steps[0] if candidate_steps else None,
        "search_steps": budget,
        "candidate_hits": len(candidate_steps),
        "actions_per_candidate_hit": budget / len(candidate_steps) if candidate_steps else None,
        "candidate_steps": candidate_steps,
        "candidate_phases_deg": candidate_phases,
        "dispersion": dispersion,
        "search_seconds": time.perf_counter() - started,
        "initialization_seconds": initialization_seconds,
        "initial_pd_sha256": initial_digest,
        "simulated_rounds": warmup + budget * 2000,
    }


def finish(output, episodes, budget):
    summary = summarize(episodes, budget)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    # 四维参数和逐步命中记录单独保存，方便导入用户已有的分析工具。
    with (output / "steps.csv").open() as source, (output / "candidates.csv").open("w") as target:
        reader = csv.DictReader(source)
        writer = csv.DictWriter(target, fieldnames=reader.fieldnames)
        writer.writeheader()
        writer.writerows(row for row in reader if int(row["candidate"]))
    fields = [
        key for key in episodes[0] if key not in ("candidate_steps", "candidate_phases_deg", "dispersion")
    ]
    with (output / "episodes.csv").open("w") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(episodes)
    plot_results(output, episodes, summary)

    def number(value):
        return "无样本" if value is None else f"{value:.2f}"

    print(
        "方法     命中数/总动作    每候选平均动作数    回合内不同参数数    回合内去重参数距离（度）",
        flush=True,
    )
    for method, values in summary["methods"].items():
        print(
            f"{method:7s} {values['candidate_hits']}/{values['total_search_steps']}             "
            f"{number(values['actions_per_candidate_hit'])}                 "
            f"{values['sum_episode_unique_settings']}                 "
            f"{number(values['mean_episode_unique_pairwise_rms_deg'])}",
            flush=True,
        )
    print(f"[Comparison] summary={output / 'summary.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, help="默认使用主仿真绑定的模型")
    parser.add_argument(
        "--simulation-config",
        type=Path,
        default=ROOT.parent / "锁模激光学习/仿真/AutomaticModeLocked/config/config.json",
    )
    parser.add_argument("--episodes", type=int, default=3, help="每种方法在各环境中的搜索回合数")
    parser.add_argument("--all-models", action="store_true", help="评估 model 中四个最佳模型和随机搜索，覆盖目标文件的五类环境")
    parser.add_argument("--workers", type=int, default=3, choices=(1,2,3), help="评估进程数，上限3")
    parser.add_argument("--model-index", type=Path, default=ROOT/"model/index.json")
    parser.add_argument("--task-manifest", type=Path, default=ROOT/"artifacts/tasks/manifest.json")
    parser.add_argument("--budget", type=int, default=32, help="每回合完整执行的动作数，默认 32")
    parser.add_argument("--seed", type=int, default=2026122200)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--deterministic", action="store_true", help="模型使用均值动作，默认沿用随机策略")
    parser.add_argument("--randomize-birefringence", action="store_true", help="每回合采样同种子的双折射扰动")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--analyze-only", type=Path, help="根据已有结果重新统计并出图，不运行仿真")
    args = parser.parse_args()
    if args.all_models or (args.analyze_only and json.loads((args.analyze_only/"manifest.json").read_text()).get("suite")=="five_domains"):
        from optics_training.search_evaluation import run_suite, analyze_suite
        if args.analyze_only:
            analyze_suite(args.analyze_only.resolve())
        else:
            run_suite(args)
        return
    if args.analyze_only:
        output = args.analyze_only.resolve()
        episodes = [json.loads(line) for line in (output / "episodes.jsonl").read_text().splitlines()]
        finish(output, episodes, json.loads((output / "manifest.json").read_text())["budget"])
        return
    if args.episodes < 1 or args.seed < 0:
        parser.error("回合数必须为正，种子必须非负")
    config = read_simulation(args.simulation_config)
    if args.model is None:
        selected = config.get("model_feedback", {}).get("model_path", "")
        if selected:
            args.model = (args.simulation_config.resolve().parent / selected).resolve()
        else:
            args.model = (
                Path((ROOT / "artifacts/latest_run.txt").read_text().strip()) / "diagnostics/latest_model.zip"
            )
    args.model = args.model.resolve()
    spec = inference_protocol(args.model)
    budget = args.budget
    if not 1 <= budget <= spec["episode_steps"]:
        parser.error(f"动作预算范围为 1 至 {spec['episode_steps']}")
    warmup = spec["warmup_rounds"]
    config.setdefault("model_feedback", {})["enabled"] = False
    config_path = cached_config(config, ROOT / "artifacts/task_cache")
    controller = PolicyController(
        args.model,
        device=args.device,
        deterministic=args.deterministic,
        simulation_config=config_path,
    )
    epc = next(e for e in config["elements"] if e["name"] == config["reinforcement_learning"]["epc"])
    initial_phases = np.array(
        [r["delta_phase_deg"] for r in sorted(epc["parameters"]["retarders"], key=lambda r: r["ID"])],
        dtype=np.float64,
    )
    stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S-%f")
    output = (args.output or ROOT / "runs" / f"candidate-comparison-{stamp}").resolve()
    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "model": str(args.model),
        "model_sha256": hashlib.sha256(args.model.read_bytes()).hexdigest(),
        "model_version": spec["id"],
        "simulation_config": str(config_path),
        "episodes_per_method": args.episodes,
        "budget": budget,
        "seeds": [args.seed + i for i in range(args.episodes)],
        "warmup_rounds": warmup,
        "rounds_per_action": 2000,
        "early_rejection": False,
        "candidate_diagnostics": controller.diagnostics,
        "initial_phases_deg": initial_phases.tolist(),
        "randomize_birefringence": args.randomize_birefringence,
        "deterministic": args.deterministic,
        "device": args.device,
        "stop_on_candidate": False,
        "initial_candidate_counted": False,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    episodes = []
    fields = [
        "method",
        "seed",
        "step",
        "candidate",
        "peak_snr",
        "pulse_count",
        "loop_count",
        "computed_rounds",
        "step_seconds",
        "ch1_deg",
        "ch2_deg",
        "ch3_deg",
        "ch4_deg",
    ]
    print(f"[Comparison] output={output} episodes={args.episodes} budget={budget}", flush=True)
    with optics_rl.RLBridge(str(config_path)) as bridge, (output / "steps.csv").open("w") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for index in range(args.episodes):
            seed = args.seed + index
            pair = []
            # 交替执行顺序，减小运行先后对墙钟计时的影响。
            for method in ("model", "random") if index % 2 == 0 else ("random", "model"):
                row = search(
                    bridge,
                    controller,
                    method,
                    seed,
                    budget,
                    warmup,
                    initial_phases,
                    args.randomize_birefringence,
                    writer,
                    file,
                )
                pair.append(row)
                episodes.append(row)
                with (output / "episodes.jsonl").open("a") as records:
                    records.write(json.dumps(row) + "\n")
                (output / "summary.json").write_text(json.dumps(summarize(episodes, budget), indent=2))
                print(
                    f"[Result] {method} seed={seed} hits={row['candidate_hits']}/{budget} "
                    f"unique_settings={row['dispersion']['unique_settings']} "
                    f"first_candidate_step={row['first_candidate_step']}",
                    flush=True,
                )
            if pair[0]["initial_pd_sha256"] != pair[1]["initial_pd_sha256"]:
                raise RuntimeError(f"种子 {seed} 的两次初始 PD 不一致，请检查仿真重置")

    finish(output, episodes, budget)


if __name__ == "__main__":
    main()
