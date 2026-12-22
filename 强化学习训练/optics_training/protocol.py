"""统一模型、回放和仿真反馈的接口版本与采样单位。"""

import json
from pathlib import Path
from zipfile import ZipFile
from . import ENV_ID
from .tasks import read_simulation


def sensor_spec(simulation):
    grid = simulation["basic_config"]["init_gauss_optical_field"]
    rl = simulation["reinforcement_learning"]
    pd = next(i["parameters"] for i in simulation["instruments"] if i["name"] == rl["instrument"])
    if pd["backend"] != "empirical" or rl["step_rounds"] != 2000:
        raise ValueError("v3 要求经验 PD 输出和 2000 圈动作间隔")
    return {
        "unit": "a.u.",
        "sample_size": grid["sample_size"],
        "sample_stride_fs": grid["sample_stride_fs"],
        **{
            k: pd[k]
            for k in (
                "backend",
                "empirical_fwhm_fs",
                "response_time_scale",
                "energy_reference_pj",
                "quantize",
            )
        },
    }


def protocol(env):
    """冻结预处理与奖励参数。传入策略的字典只含可观测量，隐藏器件参数留在仿真端。"""
    return {
        "id": ENV_ID,
        "action": "absolute_epc_v2",
        "observation": "asinh_rms_budget_v3",
        "reward": "optical_energy_spectral_kurtosis_log1p_v3",
        "sensor": sensor_spec(read_simulation(env["simulation_config"])),
        "digital_levels": env.get("digital_levels", 32767),
        "history_mode": env.get("history_mode", "full"),
        **{
            key: env[key]
            for key in (
                "episode_steps",
                "step_rounds",
                "warmup_rounds",
                "waveform_bins",
                "history_capacity",
                "preprocessing",
                "reward_config",
                "diagnostics",
            )
        },
    }


def run_root(path):
    return next(p for p in Path(path).resolve().parents if (p / "environment.json").is_file())


def verify_model(path, expected=None):
    """先查看 SB3 模型自带的 JSON 元数据，阻止旧增量动作被当作绝对设定执行。"""
    with ZipFile(path) as archive:
        actual = json.loads(archive.read("data")).get("optics_protocol")
    if not actual or actual.get("id") != ENV_ID:
        raise ValueError("仅支持 OpticsLaser-v3 模型，旧版历史特征和奖励定义不兼容")
    if expected is None:
        expected = protocol(json.loads((run_root(path) / "environment.json").read_text()))
    if actual != expected:
        diff = [k for k in expected if actual.get(k) != expected[k]]
        raise ValueError(f"策略与环境接口不匹配，差异字段为 {diff}")
    return actual


def inference_protocol(path):
    """仿真推理支持 v3 及带完整运行配置的 v1 存档，训练仍使用 verify_model。"""
    with ZipFile(path) as archive:
        actual = json.loads(archive.read("data")).get("optics_protocol")
    if actual:
        return verify_model(path)

    # v1 尚未写入模型内协议，依据同轮次的官方 RL Zoo 配置识别。
    import yaml

    root = run_root(path)
    hyperparameters = yaml.safe_load((root / "sac.yml").read_text())
    if "OpticsLaser-v1" not in hyperparameters:
        raise ValueError("旧模型需要同轮次的 OpticsLaser-v1 配置")
    env = json.loads((root / "environment.json").read_text())
    return {
        "id": "OpticsLaser-v1",
        "sensor": sensor_spec(read_simulation(env["simulation_config"])),
        "digital_levels": env.get("digital_levels", 32767),
        "history_mode": "full",
        "episode_steps": env["episode_steps"],
        "step_rounds": env["step_rounds"],
        "warmup_rounds": env["warmup_rounds"],
        "waveform_bins": env["waveform_bins"],
        "history_capacity": env["history_capacity"],
        "preprocessing": env["preprocessing"],
        "diagnostics": {"frame_alpha": 0.01, "min_width_samples": 2.0},
    }
