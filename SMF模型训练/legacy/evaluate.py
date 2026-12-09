#!/usr/bin/env python3
"""在独立测试初始场上检查单步、多步误差与学生推理耗时。"""

import argparse
import time
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from torch.utils.data import DataLoader

from smf_distill.config import local_path, read_config, write_json
from legacy.custom_data import TrajectoryDataset
from legacy.custom_losses import energy_error, relative_field_error, spectrum_power
from legacy.custom_student import SMFStudent, physical_baseline


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="包含config.json和best_model_state_dict.pt的stage目录")
    parser.add_argument("--device", default=None)
    parser.add_argument("--iterations", type=int, default=20)
    arguments = parser.parse_args()
    config = read_config(arguments.checkpoint / "config.json")
    torch.set_num_threads(config["training"]["cpu_threads"])
    device = torch.device(arguments.device or config["training"]["device"])
    dataset = TrajectoryDataset(local_path(config["data"]["directory"]), "test", config["data"]["rollout_steps"])
    saved_data = read_config(arguments.checkpoint / "dataset.json")
    if saved_data["fingerprint"] != dataset.manifest["fingerprint"]:
        raise ValueError("检查点对应的数据集已被替换")
    model = SMFStudent(config["student"], config["data"]["rollout_steps"]).to(device)
    model.load_state_dict(torch.load(arguments.checkpoint / "best_model_state_dict.pt", map_location=device, weights_only=True))
    model.eval()
    errors, energies, spectral_errors, baseline_errors = [], [], [], []
    with torch.inference_mode():
        for sample in DataLoader(dataset, batch_size=1):
            x, y, parameters = (sample[key].to(device) for key in ("x", "y", "parameters"))
            prediction = model(x=x, parameters=parameters)
            errors.append(relative_field_error(prediction, y).cpu().numpy())
            energies.append(energy_error(prediction, x).abs().cpu().numpy())
            actual, target = spectrum_power(prediction), spectrum_power(y)
            spectral_errors.append(((actual - target).square().sum(dim=-1) / target.square().sum(dim=-1).clamp_min(1e-12)).sqrt().cpu().numpy())
            baseline = x
            baseline_predictions = []
            for _ in range(model.rollout_steps):
                baseline = physical_baseline(baseline, parameters)
                baseline_predictions.append(baseline)
            baseline_errors.append(relative_field_error(torch.stack(baseline_predictions, dim=1), y).cpu().numpy())
        #单根SMF计时不含DataLoader、CPU/GPU传输或教师运行，不混用UI帧率。
        for _ in range(3):
            model.step(x, parameters)
        synchronize(device)
        started = time.perf_counter()
        for _ in range(arguments.iterations):
            model.step(x, parameters)
        synchronize(device)
        step_ms = (time.perf_counter() - started) * 1000 / arguments.iterations
    errors, energies = np.concatenate(errors), np.concatenate(energies)
    report = {
        "device": str(device), "sample_size": x.shape[-1], "test_trajectories": len(dataset),
        "relative_complex_field_error_by_step": errors.mean(axis=0).tolist(),
        "field_error_p95_by_step": np.percentile(errors, 95, axis=0).tolist(),
        "relative_energy_error_vs_input_by_step": energies.mean(axis=0).tolist(),
        "relative_spectrum_error_by_step": np.concatenate(spectral_errors).mean(axis=0).tolist(),
        "coarse_ssfm_field_error_by_step": np.concatenate(baseline_errors).mean(axis=0).tolist(),
        "student_device_step_ms": step_ms,
        "teacher_generation_call_ms_including_transfer_and_warmup": dataset.manifest["teacher_call_ms_mean"],
        "note": "两个耗时口径不同，不据此计算加速比；重复SMF不是激光腔往返"
    }
    write_json(arguments.checkpoint / "evaluation.json", report)
    print(__import__("json").dumps(report, ensure_ascii=False, indent=4))


if __name__ == "__main__":
    main()
