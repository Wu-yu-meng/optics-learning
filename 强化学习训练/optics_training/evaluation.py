"""同种子配对搜索，独立统计调节、固定 EPC 保持与分支恢复的代价。"""

import json
from pathlib import Path
import time
import numpy as np
import torch
from .env import LaserEnv


def evaluate_search(
    model,
    env_kwargs,
    seeds,
    budget=32,
    hold_rounds=10000,
    stability_tolerance=0.2,
    mode="stochastic",
    output=None,
    should_stop=None,
):
    if hold_rounds <= 0 or hold_rounds % 2000:
        raise ValueError("验证保持圈数必须是2000的正整数倍")
    if not seeds or budget < 1:
        raise ValueError("评估至少需要一个种子和一次动作")
    if budget > env_kwargs.get("episode_steps", 32):
        raise ValueError("搜索预算不能超过环境episode_steps")
    episodes = []
    output = Path(output) if output else None
    if output:
        output.mkdir(parents=True, exist_ok=True)
    env = LaserEnv(**{**env_kwargs, "early_rejection": {"enabled": False}})
    devices = [model.device.index or 0] if model is not None and model.device.type == "cuda" else []
    try:
        # 隔离策略采样的随机数流，验证结束后恢复训练的随机状态。
        with torch.random.fork_rng(devices=devices):
            for index, seed in enumerate(seeds):
                if should_stop and should_stop():
                    break
                torch.manual_seed(seed)
                rng = np.random.default_rng(seed)
                started = time.perf_counter()
                observation, reset_info = env.reset(seed=int(seed), options={"task_index": index})
                success, first_step, holds, return_sum, candidates = False, None, 0, 0.0, 0
                search_steps = 0
                actions, replay_rounds = [], 0
                interrupted = False
                for step in range(1, budget + 1):
                    if should_stop and should_stop():
                        interrupted = True
                        break
                    if mode == "random":
                        action = rng.uniform(-1, 1, 4).astype(np.float32)
                    else:
                        action, _ = model.predict(observation, deterministic=mode == "deterministic")
                    actions.append(action.copy())
                    observation, reward, _, _, info = env.step(action)
                    search_steps = step
                    return_sum += reward
                    row = {
                        "seed": int(seed),
                        "mode": mode,
                        "step": step,
                        "reward": reward,
                        "candidate": info["pulse_candidate"],
                        "energy_pj": info["energy_pj"],
                        "spectral_kurtosis": info["spectral_kurtosis"],
                        "objective_pj": info["objective_pj"],
                        "pulse_count": info["pulse_count"],
                        "foreground_area": info["foreground_area"],
                        "mean_width_samples": info["mean_width_samples"],
                        "control": info["epc_control"],
                        "increment": info["executed_increment"],
                        "hold_samples": [],
                        "verified": False,
                    }
                    if info["pulse_candidate"]:
                        candidates += 1
                        samples = [info]
                        for _ in range(hold_rounds // 2000):
                            if should_stop and should_stop():
                                break
                            measurement, _ = env.hold_for_evaluation()
                            holds += 1
                            samples.append(measurement)
                            row["hold_samples"].append(measurement)
                            if not measurement["pulse_candidate"]:
                                break
                        # 保持期的每帧都要通过检测，脉冲数不变，面积和峰宽的变异系数分别达标。
                        interrupted = bool(should_stop and should_stop())
                        areas = np.array([s["foreground_area"] for s in samples])
                        widths = np.array([s["mean_width_samples"] for s in samples])
                        cvs = [float(v.std() / max(v.mean(), 1e-12)) for v in (areas, widths)]
                        success = bool(
                            len(samples) == 1 + hold_rounds // 2000
                            and all(s["pulse_candidate"] for s in samples)
                            and len({s["pulse_count"] for s in samples}) == 1
                            and max(cvs) <= stability_tolerance
                        )
                        row["hold_cv"] = cvs
                        row["verified"] = success
                        if output and row["hold_samples"]:
                            snapshot = env.get_last_measurement()
                            np.savez(
                                output / f"hold_{seed}_{step}.npz",
                                **{k: snapshot[k] for k in ("signal", "sample_stride_s", "start_time_s")},
                            )
                        if not success and step < budget and not interrupted:
                            # 只在保持失败且还有下一步时重放。恢复原始光场、EDF 状态和全部观测，
                            # 不再次调用策略，保持分支的额外圈数不进入搜索序列。
                            env.reset(seed=int(seed), options={"task_index": index})
                            for previous_action in actions:
                                restored, *_ = env.step(previous_action)
                            replay_rounds += env.warmup_rounds + len(actions) * env.step_rounds
                            if not np.array_equal(restored["history"], observation["history"]):
                                raise RuntimeError("同种子仿真未复现搜索历史，不能继续配对评估")
                    if output:
                        with (output / "steps.jsonl").open("a") as file:
                            file.write(json.dumps(row) + "\n")
                    if interrupted:
                        break
                    if success:
                        first_step = step
                        break
                if interrupted:
                    break
                episodes.append(
                    {
                        "seed": int(seed),
                        "task": reset_info["task"],
                        "mode": mode,
                        "success": success,
                        "first_success_step": first_step,
                        "search_steps": search_steps,
                        "hold_rounds": holds * 2000,
                        "replay_rounds": replay_rounds,
                        "simulated_rounds": env.warmup_rounds
                        + search_steps * 2000
                        + holds * 2000
                        + replay_rounds,
                        "return": return_sum,
                        "candidates": candidates,
                        "seconds": time.perf_counter() - started,
                    }
                )
                if output and search_steps:
                    np.savez(
                        output / f"waveform_{seed}.npz",
                        **{
                            k: v
                            for k, v in env.get_last_measurement().items()
                            if k in ("signal", "start_time_s", "sample_stride_s")
                        },
                    )
                print(
                    f"[Evaluation] {mode} seed={seed} success={success} steps={search_steps} hold={holds * 2000}",
                    flush=True,
                )
    finally:
        env.close()
    n = len(episodes)
    summary = {
        "mode": mode,
        "tasks": n,
        "budget": budget,
        "success_rate": float(np.mean([e["success"] for e in episodes])) if n else 0,
        "success_curve": [
            sum(e["success"] and e["first_success_step"] <= k for e in episodes) / max(n, 1)
            for k in range(1, budget + 1)
        ],
        "mean_budgeted_steps": float(np.mean([e["first_success_step"] or budget for e in episodes]))
        if n
        else None,
        "mean_seconds": float(np.mean([e["seconds"] for e in episodes])) if n else None,
        "verified_candidates": sum(e["success"] for e in episodes),
        "candidate_attempts": sum(e["candidates"] for e in episodes),
        "episodes": episodes,
    }
    if output:
        (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary
