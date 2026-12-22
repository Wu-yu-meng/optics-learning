"""使用 SB3 回调记录交互、梯度更新、评估结果与配套的回放检查点。"""

import csv
import shutil
import json
from pathlib import Path
import time
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import Figure
import torch
from .evaluation import evaluate_search


def parameter_vector(module):
    return torch.cat([p.detach().cpu().flatten() for p in module.parameters()]).clone()


class TrainingMetricsCallback(BaseCallback):
    def __init__(
        self,
        output_directory,
        evaluation_kwargs,
        evaluation=None,
        verbose=1,
        deadline_epoch=None,
        stop_file=None,
        stop_margin_seconds=120,
        step_offset=0,
        checkpoint_freq=0,
        interface=None,
        resume_state=None,
    ):
        super().__init__(verbose)
        self.output = Path(output_directory)
        self.evaluation_kwargs = evaluation_kwargs
        self.evaluation = evaluation or {}
        self.finished = False
        self.best_reward = -np.inf
        self.best_validation = (-1, -np.inf)
        self.rows, self.losses = [], {}
        self.last_evaluation_step, self.last_evaluation = None, None
        self.deadline_epoch, self.stop_margin_seconds = deadline_epoch, stop_margin_seconds
        self.stop_file = Path(stop_file) if stop_file else None
        self.stop_reason = None
        self.step_offset = step_offset
        self.interface = interface
        self.resume_state = resume_state
        self.checkpoint_freq = checkpoint_freq

    def _requested_stop(self):
        if self.stop_file and self.stop_file.exists():
            return "stop_file"
        if self.deadline_epoch is not None and time.time() >= self.deadline_epoch - self.stop_margin_seconds:
            return "deadline_save_margin"
        return None

    def _status(self, stage, **values):
        (self.output / "status.json").write_text(
            json.dumps(
                {
                    "stage": stage,
                    "timesteps": self.num_timesteps,
                    "cumulative_steps": self.step_offset + self.num_timesteps,
                    **values,
                },
                indent=2,
            )
        )

    def _capture_losses(self):
        for key, value in self.logger.name_to_value.items():
            if key in ("train/actor_loss", "train/critic_loss", "train/ent_coef_loss", "train/ent_coef"):
                value = float(value)
                if not np.isfinite(value):
                    raise FloatingPointError(f"{key}出现非有限值")
                if key == "train/critic_loss" and value < 0:
                    raise FloatingPointError("Critic 的均方误差出现负值")
                self.losses[key] = value
        # SB3 在收集动作之后更新网络。把损失写回真正触发更新的那一步。
        if self.rows and "train/actor_loss" in self.logger.name_to_value:
            self.rows[-1].update({k.split("/")[-1]: v for k, v in self.losses.items()})
            self.rows[-1]["gradient_updates"] = self.model._n_updates
            self.logger.record("validation/gradient_updates", self.model._n_updates)
            self.logger.dump(step=self.num_timesteps)

    def _save_pair(self, path, steps):
        """在同一更新边界保存优化器、策略和回放，最后写入完成标记。"""
        path.mkdir(parents=True, exist_ok=True)
        self.model.save(path / "latest_model")
        self.model.save_replay_buffer(path / "replay_buffer.pkl")
        metadata = {
            "protocol": self.interface,
            "cumulative_steps": self.step_offset + steps,
            "gradient_updates": self.model._n_updates,
            "buffer_size": self.model.replay_buffer.buffer_size,
            "buffer_pos": self.model.replay_buffer.pos,
            "buffer_full": self.model.replay_buffer.full,
        }
        (path / "metadata.json").write_text(json.dumps(metadata, indent=2))

    def _checkpoint(self):
        # 每份回放约 1 GB。写完才发布新目录，随后仅移除本次运行的上一个定期检查点。
        root = self.output.parent / "checkpoints"
        path = root / f"step_{self.step_offset + self.num_timesteps:06d}"
        pending = root / (".pending_" + path.name)
        self._save_pair(pending, self.num_timesteps)
        pending.rename(path)
        if hasattr(self, "last_checkpoint"):
            shutil.rmtree(self.last_checkpoint)
        self.last_checkpoint = path

    def _on_training_start(self):
        self.output.mkdir(parents=True, exist_ok=True)
        self.started = time.perf_counter()
        self.initial_updates = self.model._n_updates
        if self.resume_state:
            buffer = self.model.replay_buffer
            loaded = (self.initial_updates, buffer.pos, buffer.full)
            saved = tuple(self.resume_state[k] for k in ("gradient_updates", "buffer_pos", "buffer_full"))
            if loaded != saved or buffer.observation_space != self.model.observation_space:
                raise ValueError("模型、更新计数与回放检查点不一致")
        self.initial_actor = parameter_vector(self.model.actor)
        self.initial_critic = parameter_vector(self.model.critic)
        self.model.optics_protocol = self.interface
        self.model.save(self.output / "initial_model")
        network = {
            "actor_parameters": self.initial_actor.numel(),
            "critic_parameters": self.initial_critic.numel(),
            "policy_parameters_including_targets": sum(p.numel() for p in self.model.policy.parameters()),
            "observation_shapes": {k: list(v.shape) for k, v in self.model.observation_space.spaces.items()},
            "action_shape": list(self.model.action_space.shape),
            "device": str(self.model.device),
            "architecture": str(self.model.policy),
        }
        (self.output / "network.json").write_text(json.dumps(network, indent=2))
        self.logger.record("validation/actor_parameters", network["actor_parameters"])
        self.before = self._evaluate("before") if self.evaluation.get("before", False) else {"skipped": True}
        self._status("training")

    def _evaluate(self, stage):
        if not self.evaluation.get("enabled", True) or self._requested_stop():
            return {"skipped": True}
        seeds = self.evaluation.get("seeds", [2026122190 + i for i in range(5)])
        self._status(f"evaluation_{stage}")
        result = evaluate_search(
            self.model,
            self.evaluation_kwargs,
            seeds,
            budget=self.evaluation.get("budget", 32),
            hold_rounds=self.evaluation.get("hold_rounds", 10000),
            stability_tolerance=self.evaluation.get("stability_tolerance", 0.2),
            output=self.output / "evaluations" / f"{stage}_{self.num_timesteps}",
            should_stop=self._requested_stop,
        )
        if result["tasks"] == len(seeds):
            rank = (result["success_rate"], -result["mean_budgeted_steps"], -result["mean_seconds"])
            if rank > self.best_validation:
                self.best_validation = rank
                self.model.save(self.output / "best_model")
            for key in ("success_rate", "mean_budgeted_steps", "mean_seconds"):
                self.logger.record(f"evaluation/{key}", result[key])
        self.last_evaluation_step, self.last_evaluation = self.num_timesteps, result
        self._status("training")
        return result

    def _save_waveform(self, name, measurement):
        signal = np.asarray(measurement["signal"])
        coordinate = (
            measurement["start_time_s"] + np.arange(signal.size) * measurement["sample_stride_s"]
        ) * 1e12
        np.savez(self.output / f"{name}.npz", signal=signal, time_ps=coordinate)
        figure, axis = plt.subplots(figsize=(8, 3))
        axis.plot(coordinate, signal, linewidth=0.8)
        axis.set(xlabel="Simulation time (ps)", ylabel="PD signal (a.u.)", title=name)
        axis.grid(alpha=0.25)
        figure.tight_layout()
        figure.savefig(self.output / f"{name}.png", dpi=120)
        self.logger.record(
            f"waveform/{name}", Figure(figure, close=True), exclude=("stdout", "log", "json", "csv")
        )

    def _on_step(self):
        info = self.locals["infos"][0]
        row = {
            "step": self.num_timesteps,
            "cumulative_step": self.step_offset + self.num_timesteps,
            "reward": float(self.locals["rewards"][0]),
            "energy_pj": info["energy_pj"],
            "spectral_kurtosis": info["spectral_kurtosis"],
            "objective_pj": info["objective_pj"],
            "elapsed_seconds": time.perf_counter() - self.started,
            "action_seconds": info["step_seconds"],
            "loop_count": info["loop_count"],
            "rounds": info["advanced_rounds"],
            "computed_rounds": info.get("computed_rounds", info["advanced_rounds"]),
            "early_rejected": int(info.get("early_rejected", False)),
            "peak_snr": info["peak_snr"],
            "foreground_fraction": info["foreground_fraction"],
            "candidate": int(info["pulse_candidate"]),
            "pulse_count": info["pulse_count"],
            "boundary_fraction": float(np.mean([u in (0, 1) for u in info["epc_control"]])),
            "simulation_seed": info["simulation_seed"],
            "task_id": info["task_id"],
            "increment_norm": float(np.linalg.norm(info["executed_increment"])),
        }
        for channel, (u, delta) in enumerate(zip(info["epc_control"], info["executed_increment"]), 1):
            row[f"u{channel}"], row[f"du{channel}"] = u, delta
            self.logger.record(f"control/u{channel}", u)
        self.rows.append(row)
        with (self.output / "steps.jsonl").open("a") as file:
            file.write(json.dumps({**row, "hidden_phases_deg": info["epc_phases_deg"]}) + "\n")
        for key in (
            "reward",
            "energy_pj",
            "spectral_kurtosis",
            "objective_pj",
            "peak_snr",
            "foreground_fraction",
            "candidate",
            "increment_norm",
        ):
            self.logger.record(f"laser/{key}", row[key])
        self.logger.record("timing/action_seconds", row["action_seconds"])
        self.logger.record("physics/rounds_per_action", row["rounds"])
        self.logger.record("physics/computed_rounds", row["computed_rounds"])
        self.logger.record("acceleration/early_rejected", row["early_rejected"])
        self.logger.record("control/boundary_fraction", row["boundary_fraction"])
        self.logger.record("laser/pulse_count", row["pulse_count"])
        self.logger.record("time/actions_per_second", self.num_timesteps / max(row["elapsed_seconds"], 0.001))
        # 展示光场目标最高时的 PD 波形。模型选优仅用独立保持评估。
        if row["reward"] > self.best_reward:
            self.best_reward = row["reward"]
            self._save_waveform(
                "best_training_waveform",
                self.training_env.env_method("get_last_measurement", last_action=True)[0],
            )
        self.stop_reason = self._requested_stop()
        self.logger.dump(step=self.num_timesteps)
        self._status("training", gradient_updates=self.model._n_updates, last_step=row)
        print(
            f"[LaserRL] step={row['step']} reward={row['reward']:.6g} E/k={row['objective_pj']:.5g} candidate={bool(row['candidate'])} K={row['rounds']} computed={row['computed_rounds']} early={bool(row['early_rejected'])} {row['action_seconds']:.2f}s",
            flush=True,
        )
        return self.stop_reason is None

    def _on_rollout_start(self):
        # on_step 在写入回放之前执行，下一轮开始时上一条转移和梯度更新才都已完成。
        self._capture_losses()
        if self.num_timesteps and self.checkpoint_freq and self.num_timesteps % self.checkpoint_freq == 0:
            self._checkpoint()
        freq = self.evaluation.get("frequency", 1000)
        if (
            self.num_timesteps > 0
            and freq > 0
            and self.num_timesteps % freq == 0
            and self.last_evaluation_step != self.num_timesteps
            and not self._requested_stop()
        ):
            self._evaluate("periodic")

    def _on_training_end(self):
        if self.finished:
            return
        self.finished = True
        self._capture_losses()
        # on_step 请求中止时，SB3 会跳过最后一次转移入库。续训从实际入库步数计数。
        stored_steps = self.num_timesteps - int(self.stop_reason is not None)
        self._save_pair(self.output, stored_steps)
        actor_delta = float(torch.linalg.vector_norm(parameter_vector(self.model.actor) - self.initial_actor))
        critic_delta = float(
            torch.linalg.vector_norm(parameter_vector(self.model.critic) - self.initial_critic)
        )
        after = (
            (
                self.last_evaluation
                if self.last_evaluation_step == self.num_timesteps
                else self._evaluate("after")
            )
            if self.evaluation.get("after", True)
            else {"skipped": True}
        )
        report = {
            "algorithm": "SB3 SAC / official RL Zoo v2.9.2",
            "timesteps": self.num_timesteps,
            "cumulative_steps": self.step_offset + stored_steps,
            "gradient_updates": self.model._n_updates,
            "new_gradient_updates": self.model._n_updates - self.initial_updates,
            "device": str(self.model.device),
            "actor_parameter_change_l2": actor_delta,
            "critic_parameter_change_l2": critic_delta,
            "final_losses": self.losses,
            "candidate_steps": sum(row["candidate"] for row in self.rows),
            "boundary_fraction": float(np.mean([row["boundary_fraction"] for row in self.rows]))
            if self.rows
            else None,
            "training_counters": self.training_env.env_method("get_training_counters")[0],
            "elapsed_seconds": time.perf_counter() - self.started,
            "before": self.before,
            "after": after,
            "stop_reason": self.stop_reason or self._requested_stop() or "total_timesteps",
            "pipeline_validation_passed": bool(
                self.model._n_updates > self.initial_updates
                and actor_delta > 0
                and critic_delta > 0
                and len(self.losses) >= 2
            ),
        }
        (self.output / "report.json").write_text(json.dumps(report, indent=2))
        if self.rows:
            with (self.output / "steps.csv").open("w") as file:
                writer = csv.DictWriter(
                    file, fieldnames=list(dict.fromkeys(key for row in self.rows for key in row))
                )
                writer.writeheader()
                writer.writerows(self.rows)
        self.logger.record("validation/actor_parameter_change_l2", actor_delta)
        self.logger.record("validation/critic_parameter_change_l2", critic_delta)
        self.logger.dump(step=self.num_timesteps)
        self._status("completed", report=report)
        print(f"[LaserRL] report={self.output / 'report.json'}", flush=True)
