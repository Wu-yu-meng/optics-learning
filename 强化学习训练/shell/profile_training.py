"""使用现有模型、回放和 SB3 SAC 测量短训练耗时，分离环境、更新和保存。"""

import argparse
from collections import defaultdict
from contextlib import contextmanager
from datetime import datetime
import json
from pathlib import Path
import sys
import time
from zoneinfo import ZoneInfo

import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import DummyVecEnv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from optics_training.env import LaserEnv
from optics_training.callbacks import TrainingMetricsCallback
from optics_training.protocol import inference_protocol


TIMES = defaultdict(list)


@contextmanager
def measure(name):
    started = time.perf_counter()
    try:
        yield
    finally:
        TIMES[name].append(time.perf_counter() - started)


class TimedEnvironment(LaserEnv):
    def reset(self, *args, **kwargs):
        with measure("environment_reset"):
            return super().reset(*args, **kwargs)

    def step(self, action):
        with measure("environment_step"):
            return super().step(action)

    def _propagate(self, *args, **kwargs):
        with measure("propagation_and_detection"):
            return super()._propagate(*args, **kwargs)

    def _observation(self, *args, **kwargs):
        with measure("observation_encoding"):
            return super()._observation(*args, **kwargs)


class TimedSAC(SAC):
    def _sample_action(self, *args, **kwargs):
        with measure("policy_action"):
            return super()._sample_action(*args, **kwargs)

    def train(self, *args, **kwargs):
        with measure("gradient_update"):
            return super().train(*args, **kwargs)


class TimedCallback(TrainingMetricsCallback):
    def _save_pair(self, *args, **kwargs):
        with measure("checkpoint_save"):
            return super()._save_pair(*args, **kwargs)

    def _on_step(self):
        with measure("callback_step"):
            return super()._on_step()

    def _on_rollout_start(self):
        with measure("callback_rollout"):
            return super()._on_rollout_start()

    def _on_training_start(self):
        with measure("callback_start"):
            return super()._on_training_start()

    def _on_training_end(self):
        with measure("callback_end"):
            return super()._on_training_end()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, default=ROOT / "configs/train_5k.json")
    parser.add_argument("--model", type=Path, default=ROOT / "model/sac-v3-5k-20261221-231417/best_model.zip")
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.steps <= 0:
        parser.error("测速步数必须为正")
    stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S")
    output = (args.output or ROOT / "artifacts/performance" / f"training-{stamp}").resolve()
    output.mkdir(parents=True, exist_ok=False)
    profile = json.loads(args.profile.read_text())
    replay = args.replay
    if replay is None:
        source = json.loads((args.model.parent / "model_info.json").read_text())["source_model"]
        replay = Path(source).parent / "replay_buffer.pkl"
    environment = {
        **profile["env"],
        "simulation_config": str((ROOT.parent / profile["simulation_config"]).resolve()),
        "cache_directory": str(ROOT / "artifacts/task_cache"),
    }
    simulation = json.loads(Path(environment["simulation_config"]).read_text())
    grid = simulation["basic_config"]["init_gauss_optical_field"]
    torch.set_num_threads(1)
    vec = DummyVecEnv([lambda: TimedEnvironment(**environment)])
    vec.seed(profile["seed"])
    try:
        with measure("model_and_replay_load"):
            model = TimedSAC.load(args.model, env=vec, device=args.device)
            model.load_replay_buffer(replay)
        model.set_logger(configure(str(output / "logger"), ["csv", "tensorboard"]))
        callback = TimedCallback(
            output / "diagnostics", environment,
            evaluation={"enabled": False, "before": False, "after": False},
            checkpoint_freq=0, interface=inference_protocol(args.model),
        )
        initial_steps, initial_updates = model.num_timesteps, model._n_updates
        print(f"[Training Profile] actions={args.steps} device={args.device} output={output}", flush=True)
        started = time.perf_counter()
        # 使用 SB3 原训练过程，从已有回放立即开始每动作一次梯度更新。
        model.learn(total_timesteps=args.steps, reset_num_timesteps=False, callback=callback, log_interval=1)
        elapsed = time.perf_counter() - started
        total = lambda name: sum(TIMES[name])
        callback_total = sum(total(key) for key in ("callback_step", "callback_rollout", "callback_start", "callback_end"))
        categories = {
            "environment_step": total("environment_step"),
            "environment_reset": total("environment_reset"),
            "policy_action": total("policy_action"),
            "gradient_update": total("gradient_update"),
            "checkpoint_save": total("checkpoint_save"),
            "logging_and_callbacks": callback_total - total("checkpoint_save"),
        }
        categories["sb3_other"] = elapsed - sum(categories.values())
        rows = callback.rows
        groups = {}
        for label, selected in (("early", [r for r in rows if r["early_rejected"]]),
                                ("full", [r for r in rows if not r["early_rejected"]])):
            groups[label] = {"count": len(selected), "mean_action_seconds": float(np.mean([r["action_seconds"] for r in selected])) if selected else None}
        saved_bytes = sum(p.stat().st_size for p in (output / "diagnostics").glob("*.zip"))
        replay_path = output / "diagnostics/replay_buffer.pkl"
        if replay_path.is_file():
            saved_bytes += replay_path.stat().st_size
            replay_path.unlink()
        # 测速仅保留日志和统计，模型与回放文件测完即删除。
        for path in (output / "diagnostics").glob("*.zip"):
            path.unlink()
        for name in ("metadata.json",):
            (output / "diagnostics" / name).unlink(missing_ok=True)
        report = {
            "steps": model.num_timesteps - initial_steps,
            "gradient_updates": model._n_updates - initial_updates,
            "device": str(model.device), "wall_seconds": elapsed,
            "model_and_replay_load_seconds": total("model_and_replay_load"),
            "categories_seconds": categories,
            "categories_percent": {key: value / elapsed * 100 for key, value in categories.items()},
            "details": {key: {"calls": len(values), "seconds": sum(values), "mean_seconds": float(np.mean(values)), "individual_seconds": values} for key, values in TIMES.items()},
            "actions": groups, "environment_counters": vec.env_method("get_training_counters")[0],
            "checkpoint_bytes_written_then_removed": saved_bytes,
            "periodic_evaluation": False, "sample_size": grid["sample_size"], "sample_stride_fs": grid["sample_stride_fs"],
            "source_model": str(args.model.resolve()), "source_replay": str(replay.resolve()),
        }
        (output / "timing_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        lines = ["# 当前配置短训练耗时", "", f"{report['steps']} 次动作、{report['gradient_updates']} 次梯度更新，SAC 设备 {report['device']}，总计 {elapsed:.2f} 秒。每步名义传播2000圈，保留当前提前返回。此测试关闭周期评估。", "", "| 环节 | 秒 | 占比 |", "|---|---:|---:|"]
        for key, value in categories.items():
            lines.append(f"| {key} | {value:.3f} | {value / elapsed * 100:.1f}% |")
        lines += ["", f"模型与回放加载另计 {total('model_and_replay_load'):.2f} 秒。保存耗时实际写入了模型和回放，测速副本随后删除。", "", "详细数据见 [timing_report.json](timing_report.json)。", ""]
        (output / "README.md").write_text("\n".join(lines))
        print("[Training Profile] " + json.dumps(report, ensure_ascii=False), flush=True)
    finally:
        vec.close()


if __name__ == "__main__":
    main()
