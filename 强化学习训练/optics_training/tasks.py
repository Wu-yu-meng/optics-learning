"""每个回合固定隐藏器件参数，按光纤参数与网格复用 SMF 引擎。"""

import copy
import hashlib
import json
from pathlib import Path
import numpy as np


def read_simulation(path):
    path = Path(path).resolve()
    config = json.loads(path.read_text())
    for key in ("openvino_model_directory", "tensorrt_model_directory"):
        if key in config["basic_config"]["SMF"]:
            config["basic_config"]["SMF"][key] = str(
                (path.parent / config["basic_config"]["SMF"][key]).resolve()
            )
    edf=config["basic_config"].get("EDF", {})
    if "tensorrt_model_directory" in edf:
        edf["tensorrt_model_directory"]=str((path.parent/edf["tensorrt_model_directory"]).resolve())
    for instrument in config["instruments"]:
        p = instrument["parameters"]
        if "empirical_model_path" in p:
            p["empirical_model_path"] = str((path.parent / p["empirical_model_path"]).resolve())
    config.setdefault("profiling", {})["enabled"] = False
    config["reinforcement_learning"]["render_ui"] = False
    config["random_search"]["enabled"] = False
    return config


def cached_config(config, directory):
    config = copy.deepcopy(config)
    directory = Path(directory).resolve()
    smf = config["basic_config"]["SMF"]
    signature = {
        "grid": config["basic_config"]["init_gauss_optical_field"],
        "step": smf["step_length_m"],
        "elements": [e for e in config["elements"] if e["type"] == "SMF"],
    }
    digest = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:16]
    smf["tensorrt_model_directory"] = str(directory / "engines" / digest / "trt")
    smf["openvino_model_directory"] = str(directory / "engines" / digest / "ov")
    if "EDF" in config["basic_config"] or any(e["type"]=="EDF" and e["parameters"].get("backend")=="tensorrt" for e in config["elements"]):
        # 引擎只依赖增益参数和网格。每回合的噪声能量与种子由显式噪声输入承载。
        gain_keys=("g_0_per_m","saturation_energy_pj","length_m","gain_bandwidth_thz","gain_recovery_time_s","time_dependent_gain_per_m","noise_bandwidth_thz")
        signature={"grid":config["basic_config"]["init_gauss_optical_field"],
                   "edf":[{key:e["parameters"].get(key,0) for key in gain_keys} for e in config["elements"] if e["type"]=="EDF"]}
        edf_digest=hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()[:16]
        config["basic_config"].setdefault("EDF",{})["tensorrt_model_directory"]=str(directory/"engines"/edf_digest/"edf_trt")
    text = json.dumps(config, ensure_ascii=False, indent=2)
    key = hashlib.sha256(text.encode()).hexdigest()[:20]
    destination = directory / "configs" / f"{key}.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        destination.write_text(text)
    return destination


class EPCResponse:
    def __init__(self, rng, randomized):
        self.bias = rng.uniform(0, 360, 4) if randomized else np.zeros(4)
        self.sign = rng.choice([-1, 1], 4) if randomized else np.ones(4)
        self.span = rng.uniform(1, 2, 4) if randomized else np.ones(4)
        self.power = rng.uniform(0.7, 1.5, 4) if randomized else np.ones(4)

    def phases(self, control):
        return np.mod(self.bias + self.sign * 360 * self.span * np.asarray(control) ** self.power, 360)

    def descriptor(self):
        return {key: getattr(self, key).tolist() for key in ("bias", "sign", "span", "power")}


class TaskSampler:
    def __init__(
        self, simulation_config, cache_directory, task_manifest=None, task_split="train", domain=None
    ):
        self.base = read_simulation(simulation_config)
        self.cache = Path(cache_directory)
        self.domain = domain or {}
        self.entries = []
        if task_manifest:
            path = Path(task_manifest).resolve()
            self.entries = [e for e in json.loads(path.read_text())["tasks"] if e["split"] == task_split]
            if not self.entries:
                raise ValueError(f"任务池没有 {task_split} 划分")
            self.entries = [{**e, "config": str((path.parent / e["config"]).resolve())} for e in self.entries]

    def sample(self, seed, task_index=None):
        rng = np.random.default_rng(np.random.SeedSequence([seed, 177]))
        entry = (
            self.entries[
                int(rng.integers(len(self.entries))) if task_index is None else task_index % len(self.entries)
            ]
            if self.entries
            else None
        )
        config = read_simulation(entry["config"]) if entry else copy.deepcopy(self.base)
        factors = {
            name: float(rng.uniform(*self.domain.get(name, [1, 1])))
            for name in ("ase_scale", "pd_noise_scale", "pd_response_scale", "pd_gain")
        }
        for element in config["elements"]:
            if element["type"] == "EDF":
                element["parameters"]["noise_energy_pj_per_pass"] *= factors["ase_scale"]
        for instrument in config["instruments"]:
            if instrument["name"] == config["reinforcement_learning"]["instrument"]:
                p = instrument["parameters"]
                p["noise_multiplier"] *= factors["pd_noise_scale"]
                p["response_time_scale"] *= factors["pd_response_scale"]
        path = cached_config(config, self.cache)
        return path, {
            "id": entry["id"] if entry else "base",
            "seed": seed,
            "factors": factors,
            "config": str(path),
        }
