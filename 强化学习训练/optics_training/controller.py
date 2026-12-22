"""冻结的 SAC 反馈策略，与训练环境共享观测、动作和剩余预算的定义。"""

from pathlib import Path
import numpy as np
from stable_baselines3 import SAC
from .observations import ObservationHistory, target_control
from .protocol import inference_protocol, sensor_spec
from .tasks import read_simulation
from .pd import pulse_diagnostics


class PolicyController:
    def __init__(self, model_path, device="cpu", deterministic=False, seed=20261221, simulation_config=None):
        import torch

        torch.set_num_threads(1)
        torch.manual_seed(seed)
        self.model_path = Path(model_path).resolve()
        config = inference_protocol(self.model_path)
        self.legacy = config["id"] == "OpticsLaser-v1"
        if simulation_config and sensor_spec(read_simulation(simulation_config)) != config["sensor"]:
            raise ValueError("当前 PD 后端、标度或采样窗口与模型不一致")
        if self.legacy:
            from stable_baselines3.common.save_util import load_from_zip_file
            from .legacy import LegacyHistoryGRUExtractor, LegacyObservationHistory

            data, _, _ = load_from_zip_file(self.model_path, device="cpu")
            kwargs = {**data["policy_kwargs"], "features_extractor_class": LegacyHistoryGRUExtractor}
            self.model = SAC.load(self.model_path, device=device, custom_objects={"policy_kwargs": kwargs})
            self.history = LegacyObservationHistory(
                config["waveform_bins"], config["history_capacity"], config["preprocessing"]
            )
        else:
            self.model = SAC.load(self.model_path, device=device)
            self.history = ObservationHistory(
                config["waveform_bins"],
                config["history_capacity"],
                config["preprocessing"],
                config["episode_steps"],
                config["history_mode"],
            )
        expected = self.model.observation_space["history"].shape
        if expected != self.history.frames.shape:
            raise ValueError(f"模型输入{expected}与配置历史{self.history.frames.shape}不一致")
        self.diagnostics = config["diagnostics"]
        self.levels = config.get("digital_levels", 32767)
        self.max_actions = config.get("episode_steps", 32)
        self.deterministic = deterministic
        self.reset()

    def reset(self):
        self.history.reset()
        self.control = None
        self.increment = np.zeros(4)
        self.actions = 0

    def infer(self, signal, phases_deg):
        return self.infer_control(signal, np.asarray(phases_deg, dtype=np.float64) / 360)

    def infer_control(self, signal, control):
        """按可观测的数字控制值推理。隐藏 EPC 响应只在物理环境中作用。"""
        observed = np.asarray(control, dtype=np.float64)
        if (
            observed.shape != (4,)
            or not np.isfinite(observed).all()
            or np.any((observed < 0) | (observed > 1))
        ):
            raise ValueError("EPC必须提供4个0至1的控制值")
        if self.control is None:
            self.control = observed
        elif not np.allclose(self.control, observed, atol=1e-8, rtol=0):
            # 手动改动 EPC 时清空原搜索记忆。
            self.reset()
            self.control = observed
        # 冻结推理只读取 PD 和 EPC，光场目标只在仿真训练端计算。
        metrics = pulse_diagnostics(signal, **self.diagnostics)
        if self.actions >= self.max_actions:
            return dict(done=True, step=self.actions, control=self.control.tolist(), phases_deg=(self.control * 360).tolist(), **metrics)
        observation = self.history.append(signal, self.control, self.increment)
        action, _ = self.model.predict(observation, deterministic=self.deterministic)
        if self.legacy:
            from .legacy import increment_control

            next_control = increment_control(self.control, action, self.levels)
        else:
            next_control = target_control(action, self.levels)
        self.increment = next_control - self.control
        self.control = next_control
        self.actions += 1
        return dict(
            done=False,
            step=self.actions,
            phases_deg=(self.control * 360).tolist(),
            control=self.control.tolist(),
            increment=self.increment.tolist(),
            action=np.asarray(action).tolist(),
            **metrics,
        )
