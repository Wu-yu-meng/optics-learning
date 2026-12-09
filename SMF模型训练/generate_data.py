#!/usr/bin/env python3
"""在TensorRT/OpenVINO环境运行，缓存独立初始场的教师轨迹。"""

import argparse
import copy
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from smf_distill.config import ROOT, REPOSITORY, PARAMETER_NAMES, data_spec, digest, local_path, read_config, write_json
from smf_distill.sampling import random_field
from smf_distill.teachers import load_teacher


def prepare_teacher(config, spec, variant, directory):
    settings = config["teacher"]
    if not set(variant) <= {"gamma_per_w_m", "length_m", "beta2_ps2_per_km", "step_length_m"}:
        raise ValueError("parameter_sets只支持光纤参数；采样网格需要在teacher中统一设置")
    parameters = dict(spec["base_parameters"], **variant)
    parameters["sample_stride_fs"] = settings["sample_stride_fs"]
    if set(parameters) != set(PARAMETER_NAMES) | {"step_length_m"}:
        raise ValueError("parameter_sets只支持SMF参数；网格由teacher统一设置")
    if parameters["length_m"] < 0 or parameters["gamma_per_w_m"] < 0 or parameters["step_length_m"] <= 0:
        raise ValueError("长度和gamma需要非负，step_length_m需要为正")
    if parameters["sample_stride_fs"] != settings["sample_stride_fs"]:
        raise ValueError("不能在parameter_sets中更改采样网格")
    if settings["model_path"]:
        if variant or len(settings["parameter_sets"]) != 1:
            raise ValueError("直接读取现有模型时不能同时设置多组parameter_sets")
        path = local_path(settings["model_path"])
    else:
        simulation = copy.deepcopy(read_config(local_path(settings["simulation_config"])))
        element = next(e for e in simulation["elements"] if e["name"] == settings["element_name"])
        element["parameters"] = {key: parameters[key] for key in PARAMETER_NAMES[:3]}
        simulation["elements"] = [element]
        simulation["basic_config"]["SMF"]["step_length_m"] = parameters["step_length_m"]
        grid = simulation["basic_config"]["init_gauss_optical_field"]
        grid.update(sample_size=settings["sample_size"], sample_stride_fs=settings["sample_stride_fs"])
        directory.mkdir(parents=True, exist_ok=True)
        derived_config = directory / "teacher_config.json"
        write_json(derived_config, simulation)
        exporter = REPOSITORY / f"锁模激光学习/仿真/AutomaticModeLocked/tools/smf_{settings['backend']}/export_smf.py"
        subprocess.run([sys.executable, str(exporter), "--config", str(derived_config),
                        "--output-dir", str(directory), "--ensure"], check=True)
        suffix = ".engine" if settings["backend"] == "tensorrt" else ".xml"
        path = directory / (settings["element_name"] + suffix)
    teacher = load_teacher(settings["backend"], path, settings["openvino_device"])
    expected = dict(parameters, sample_size=settings["sample_size"])
    if any(teacher.metadata.get(key) != value for key, value in expected.items()):
        teacher.close()
        raise ValueError("教师元数据与训练配置不同，请调整配置或重新导出；不会截断或缩小教师窗口")
    return teacher, path, parameters


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/default.json")
    parser.add_argument("--overwrite", action="store_true")
    arguments = parser.parse_args()
    config = read_config(arguments.config)
    spec = data_spec(config)
    settings, teacher_settings = config["data"], config["teacher"]
    directory = local_path(settings["directory"])
    manifest_path = directory / "manifest.json"
    if manifest_path.exists() and not arguments.overwrite:
        manifest = read_config(manifest_path)
        if manifest["spec"] == spec:
            print(f"[Data] 配置匹配，复用数据集：{directory}")
            return
        raise ValueError("已有数据集配置不同，请使用其他data.directory或明确加--overwrite")
    directory.mkdir(parents=True, exist_ok=True)
    manifest_path.unlink(missing_ok=True)
    count = sum(settings[key] for key in ("train_size", "validation_size", "test_size"))
    steps, size = settings["rollout_steps"], teacher_settings["sample_size"]
    if count < 3 or min(settings[key] for key in ("train_size", "validation_size", "test_size")) < 1 or steps < 1:
        raise ValueError("train/validation/test和rollout_steps需要为正")
    shape = (count, steps + 1, 4, size)
    print(f"[Data] trajectories={shape}, FP32磁盘空间约{np.prod(shape) * 4 / 2**30:.2f} GiB", flush=True)
    trajectories = np.lib.format.open_memmap(directory / "trajectories.npy", mode="w+", dtype=np.float32, shape=shape)
    parameter_array = np.lib.format.open_memmap(directory / "parameters.npy", mode="w+", dtype=np.float32, shape=(count, 4))
    rng = np.random.default_rng(config["seed"])
    order = rng.permutation(count)
    train_end, validation_end = settings["train_size"], settings["train_size"] + settings["validation_size"]
    splits = dict(train=order[:train_end].tolist(), validation=order[train_end:validation_end].tolist(), test=order[validation_end:].tolist())
    kinds = ("gaussian", "sech", "multipulse", "noise", "cw")
    teachers, timings = [], []
    variants = teacher_settings["parameter_sets"]
    if not variants:
        raise ValueError("parameter_sets至少保留一组{}")
    #每组参数分别循环各类输入，避免参数组数恰好等于种类数时相互绑定。
    sample_kinds = [kinds[(index // len(variants)) % len(kinds)] for index in range(count)]
    for variant_index, variant in enumerate(variants):
        teacher_directory = directory / "teachers" / str(variant_index)
        teacher, model_path, parameters = prepare_teacher(config, spec, variant, teacher_directory)
        teachers.append(dict(model_path=str(model_path), parameters=parameters, metadata=teacher.metadata))
        try:
            for index in range(variant_index, count, len(variants)):
                rng = np.random.default_rng(np.random.SeedSequence([config["seed"], index]))
                field = random_field(rng, size, teacher_settings["sample_stride_fs"], settings, sample_kinds[index])
                #初始场与模型输入同样量化，避免训练数据中隐藏FP16输入舍入误差。
                field = field.astype(np.float16).astype(np.float32)
                trajectories[index, 0] = field
                parameter_array[index] = [parameters[key] for key in PARAMETER_NAMES]
                for step in range(steps):
                    started = time.perf_counter()
                    field = teacher(field)
                    timings.append((time.perf_counter() - started) * 1000)
                    if not np.all(np.isfinite(field)):
                        raise FloatingPointError(f"教师产生非有限值：sample={index}, step={step + 1}")
                    trajectories[index, step + 1] = field
                if index % 10 == 0 or index == count - 1:
                    print(f"[Data] sample={index + 1}/{count}, kind={sample_kinds[index]}", flush=True)
        finally:
            teacher.close()
    trajectories.flush()
    parameter_array.flush()
    manifest = dict(spec=spec, fingerprint=digest(spec), shape=list(shape), splits=splits,
                    kinds=sample_kinds, parameter_names=list(PARAMETER_NAMES), teachers=teachers,
                    teacher_call_ms_mean=float(np.mean(timings)), teacher_calls=len(timings))
    write_json(manifest_path, manifest)
    print(f"[Data] 已保存：{manifest_path}，教师调用平均{np.mean(timings):.3f} ms（含首次调用及输入输出传输）", flush=True)


if __name__ == "__main__":
    main()
