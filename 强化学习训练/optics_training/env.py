"""每个 EPC 动作对应一条 PD 观测，名义传播 2000 圈，训练默认启用提前返回。"""

import importlib
import os
from pathlib import Path
import sys
import time
import gymnasium as gym
import numpy as np
from .reward import OpticalReward
from .pd import pulse_diagnostics
from .early_rejection import NoiseEarlyRejection
from .observations import ObservationHistory, target_control
from .tasks import EPCResponse, TaskSampler


class LaserEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        simulation_config,
        step_rounds=2000,
        warmup_rounds=200,
        episode_steps=32,
        waveform_bins=128,
        history_capacity=33,
        history_mode="full",
        randomize_birefringence=True,
        randomize_epc_response=True,
        initial_control=None,
        digital_levels=32767,
        preprocessing=None,
        reward_config=None,
        diagnostics=None,
        task_manifest=None,
        task_split="train",
        domain=None,
        cache_directory=None,
        early_rejection=None,
        render_mode=None,
    ):
        if step_rounds != 2000:
            raise ValueError("当前训练协议每个动作固定演化2000圈")
        if not 1 <= episode_steps < history_capacity:
            raise ValueError("history_capacity必须覆盖初始观测和整个episode")
        self.step_rounds, self.warmup_rounds = int(step_rounds), int(warmup_rounds)
        self.max_episode_steps, self.waveform_bins = int(episode_steps), int(waveform_bins)
        self.history_capacity = int(history_capacity)
        self.history_mode = history_mode
        self.randomize_birefringence = bool(randomize_birefringence)
        self.randomize_epc_response = bool(randomize_epc_response)
        self.initial_control = np.asarray(
            initial_control if initial_control is not None else [0] * 4, dtype=np.float64
        )
        if self.initial_control.shape != (4,) or not np.all(
            (self.initial_control >= 0) & (self.initial_control <= 1)
        ):
            raise ValueError("initial_control需要4个[0,1]控制值")
        self.digital_levels = int(digital_levels)
        if self.digital_levels <= 0:
            raise ValueError("digital_levels必须为正数")
        self.preprocessing = dict(preprocessing)
        self.diagnostics = dict(diagnostics)
        self.score = OpticalReward(**reward_config)
        self.early_rejection = NoiseEarlyRejection(**(early_rejection or {}))
        if (
            self.early_rejection.check_interval <= 0
            or self.early_rejection.min_rounds < 2 * self.early_rejection.check_interval
        ):
            raise ValueError("提前判废需正检查间隔，并至少比较两次光场统计")
        cache = cache_directory or Path(__file__).resolve().parents[1] / "artifacts/task_cache"
        self.tasks = TaskSampler(simulation_config, cache, task_manifest, task_split, domain)
        self.frame_size = waveform_bins * 3 + 8
        self.action_space = gym.spaces.Box(-1, 1, (4,), np.float32)
        limit = max(float(self.preprocessing["clip"]), 1)
        self.observation_space = gym.spaces.Dict(
            {
                "history": gym.spaces.Box(-limit, limit, (history_capacity, self.frame_size), np.float32),
                "remaining": gym.spaces.Box(0, 1, (1,), np.float32),
                "length": gym.spaces.Box(1, history_capacity, (1,), np.int64),
            }
        )
        self._bridge, self._config_path = None, None
        self._last_result, self._last_step_result = None, None
        self.completed_episodes = 0
        self.total_simulated_rounds = 0
        self.total_nominal_rounds = 0
        self.early_rejected_steps = 0

    def _connect(self, config_path):
        if self._bridge is not None and self._config_path == config_path:
            return
        self.close()
        module_dir = Path(
            os.environ.get(
                "OPTICS_RL_MODULE_DIR", Path(__file__).resolve().parents[2] / "build/workspace/python"
            )
        )
        if str(module_dir) not in sys.path:
            sys.path.insert(0, str(module_dir))
        self._bridge = importlib.import_module("optics_rl").RLBridge(str(config_path))
        self._config_path = config_path

    def _observation(self, result, increment):
        return self.history.append(result["signal"], self.control, increment)

    def _measurement(self, result):
        if not result["normalized"]:
            raise ValueError("策略使用经验 PD 的无量纲波形，请检查示波器后端")
        result = dict(result)
        result["signal"] = np.asarray(result["signal"]) * self.task["factors"]["pd_gain"]
        return result

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._episode_seed = int(seed if seed is not None else self.np_random.integers(0, 2**63))
        config_path, self.task = self.tasks.sample(self._episode_seed, (options or {}).get("task_index"))
        self.response = EPCResponse(
            np.random.default_rng(np.random.SeedSequence([self._episode_seed, 19])),
            self.randomize_epc_response,
        )
        self.task["epc_response"] = self.response.descriptor()
        self._connect(config_path)
        self.control = np.round(self.initial_control * self.digital_levels) / self.digital_levels
        self._bridge.reset(self._episode_seed, self.randomize_birefringence)
        if self.warmup_rounds <= 0:
            raise ValueError("warmup_rounds必须为正，以便先应用隐藏EPC映射再采集初始观测")
        result = self._bridge.step(self.response.phases(self.control).tolist(), self.warmup_rounds)
        self.total_simulated_rounds += result["advanced_rounds"]
        self.total_nominal_rounds += result["advanced_rounds"]
        self.nominal_loop_count = result["loop_count"]
        self._last_result = self._measurement(result)
        self._episode_steps = 0
        self.history = ObservationHistory(
            self.waveform_bins,
            self.history_capacity,
            self.preprocessing,
            self.max_episode_steps,
            self.history_mode,
        )
        return self._observation(self._last_result, np.zeros(4)), {
            "task": self.task,
            "loop_count": result["loop_count"],
        }

    def _propagate(self, rounds, allow_early=False):
        started = time.perf_counter()
        computed, records, rejected = 0, [], False
        detector = self.early_rejection
        accelerated = allow_early and detector.enabled
        while computed < rounds:
            chunk = min(detector.check_interval, rounds - computed) if accelerated else rounds
            result = self._bridge.step(self.response.phases(self.control).tolist(), int(chunk))
            computed += result["advanced_rounds"]
            if accelerated:
                records.append(result["optical_statistics"])
                if computed < rounds and detector.reject(records, computed):
                    rejected = True
                    break
        self.total_simulated_rounds += computed
        self.total_nominal_rounds += rounds
        self.nominal_loop_count += rounds
        self.early_rejected_steps += int(rejected)
        self._last_result = self._measurement(result)
        self._last_result.update(
            computed_rounds=computed,
            early_rejected=rejected,
            computed_loop_count=result["loop_count"],
            loop_count=self.nominal_loop_count,
            advanced_rounds=rounds,
        )
        # 仅光场分支产生 reward。PD 诊断供独立评估，策略只收到 _observation 的结果。
        metrics = self.score(self._last_result["optical_statistics"])
        metrics.update(pulse_diagnostics(self._last_result["signal"], **self.diagnostics))
        return metrics, time.perf_counter() - started

    def step(self, action):
        if self._episode_steps >= self.max_episode_steps:
            raise gym.error.ResetNeeded("搜索结束，请先重置环境")
        previous = self.control
        self.control = target_control(action, self.digital_levels)
        increment = self.control - previous
        metrics, elapsed = self._propagate(self.step_rounds, allow_early=True)
        self._last_step_result = self._last_result
        self._episode_steps += 1
        # 预算耗尽就是该搜索任务的终点，末步价值目标只包含即时奖励。
        terminated = self._episode_steps >= self.max_episode_steps
        info = {
            **metrics,
            "simulation_seed": self._episode_seed,
            "task_id": self.task["id"],
            "loop_count": self._last_result["loop_count"],
            "advanced_rounds": self._last_result["advanced_rounds"],
            "computed_rounds": self._last_result["computed_rounds"],
            "early_rejected": self._last_result["early_rejected"],
            "computed_loop_count": self._last_result["computed_loop_count"],
            "step_seconds": elapsed,
            "epc_control": self.control.tolist(),
            "executed_increment": increment.tolist(),
            "epc_phases_deg": self.response.phases(self.control).tolist(),
        }
        if terminated:
            self.completed_episodes += 1
        return self._observation(self._last_result, increment), metrics["reward"], terminated, False, info

    def hold_for_evaluation(self):
        """在评估分支保持 EPC，保留原搜索历史中的真实控制增量。"""
        metrics, elapsed = self._propagate(self.step_rounds)
        self._last_step_result = self._last_result
        return metrics, elapsed

    def get_last_measurement(self, last_action=False):
        # VecEnv 在回合结束时自动重置，回调取刚执行完的动作快照，普通读取取当前观测。
        result = self._last_step_result if last_action else self._last_result
        return {
            key: result[key]
            for key in ("signal", "sample_stride_s", "start_time_s", "normalized", "epc_settings")
        }

    def get_training_counters(self):
        return {
            "simulated_rounds": self.total_simulated_rounds,
            "nominal_rounds": self.total_nominal_rounds,
            "early_rejected_steps": self.early_rejected_steps,
            "completed_episodes": self.completed_episodes,
        }

    def close(self):
        if self._bridge is not None:
            self._bridge.close()
            self._bridge = None
