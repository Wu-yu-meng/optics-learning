import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = ROOT.parent
PARAMETER_NAMES = ("gamma_per_w_m", "length_m", "beta2_ps2_per_km", "sample_stride_fs")


def read_config(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def local_path(value):
    #所有配置路径相对于SMF模型训练，Python路径不解析符号链接，保留虚拟环境。
    return Path(value) if Path(value).is_absolute() else ROOT / value


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=4) + "\n", encoding="utf-8")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def data_spec(config):
    teacher = config["teacher"]
    simulation = read_config(local_path(teacher["simulation_config"]))
    element = next(e for e in simulation["elements"] if e["name"] == teacher["element_name"])
    if element["type"] != "SMF":
        raise ValueError("teacher.element_name必须指向SMF")
    parameters = dict(element["parameters"], step_length_m=simulation["basic_config"]["SMF"]["step_length_m"])
    return {
        "seed": config["seed"], "backend": teacher["backend"],
        "sample_size": teacher["sample_size"], "sample_stride_fs": teacher["sample_stride_fs"],
        "element_name": teacher["element_name"], "base_parameters": parameters,
        "parameter_sets": teacher["parameter_sets"], "model_path": teacher["model_path"],
        "data": config["data"], "channels": ["ReX", "ImX", "ReY", "ImY"],
        "field_units": "sqrt(W)", "version": 1
    }
