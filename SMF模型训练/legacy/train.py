#!/usr/bin/env python3
"""使用NeuralOperator官方Trainer，先单步蒸馏，再短轨迹自回归训练。"""

import argparse
import random
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from neuralop.training import Trainer
from torch.utils.data import DataLoader

from smf_distill.config import ROOT, data_spec, local_path, read_config, write_json
from legacy.custom_data import TrajectoryDataset
from legacy.custom_losses import DistillationLoss, FieldMetric
from legacy.custom_student import SMFStudent


class SMFTrainer(Trainer):
    def resume_state_from_dir(self, save_dir):
        super().resume_state_from_dir(save_dir)
        #2.0.0的Trainer默认从已保存的epoch重跑，这里从下一epoch继续。
        manifest = torch.load(Path(save_dir) / "manifest.pt", map_location="cpu", weights_only=True)
        self.start_epoch = manifest["epoch"] + 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parent / "configs/default.json")
    parser.add_argument("--resume", type=Path, help="恢复某一stage目录中的官方Trainer检查点")
    arguments = parser.parse_args()
    config = read_config(arguments.config)
    settings = config["training"]
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    torch.set_num_threads(settings["cpu_threads"])
    if settings["device"].startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("配置要求CUDA，但当前PyTorch没有可用CUDA；可显式把device改为cpu")
    directory, output_directory = local_path(config["data"]["directory"]), local_path(settings["output_directory"])
    manifest = read_config(directory / "manifest.json")
    if manifest["spec"] != data_spec(config):
        raise ValueError("配置与缓存数据不一致，请先重新生成数据，或使用生成数据时的配置")
    if config["student"]["n_modes"] > config["teacher"]["sample_size"]:
        raise ValueError("student.n_modes不能超过样本点数")
    model = SMFStudent(config["student"]).to(settings["device"])
    parameter_count = sum(p.numel() for p in model.parameters())
    output_directory.mkdir(parents=True, exist_ok=True)
    write_json(output_directory / "config.json", config)
    write_json(output_directory / "dataset.json", dict(directory=str(directory), fingerprint=manifest["fingerprint"]))
    print(f"[Train] {config['student']['architecture']}，参数项={parameter_count}（复权重每项含两个实数），设备={settings['device']}", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"])
    loss = DistillationLoss(settings["energy_weight"], settings["spectrum_weight"])
    records = []
    resume = arguments.resume.resolve() if arguments.resume else None
    if resume and read_config(resume / "dataset.json")["fingerprint"] != manifest["fingerprint"]:
        raise ValueError("恢复检查点的数据集与当前配置不同")
    for stage in settings["stages"]:
        if resume and resume.name != stage["name"]:
            continue
        horizon = stage["rollout_steps"]
        model.rollout_steps = horizon
        train_dataset = TrajectoryDataset(directory, "train", horizon)
        validation_dataset = TrajectoryDataset(directory, "validation", horizon)
        loader_arguments = dict(batch_size=settings["batch_size"], num_workers=settings["num_workers"],
                                pin_memory=settings["device"].startswith("cuda"))
        train_loader = DataLoader(train_dataset, shuffle=True, **loader_arguments)
        validation_loader = DataLoader(validation_dataset, shuffle=False, **loader_arguments)
        stage_directory = output_directory / stage["name"]
        write_json(stage_directory / "config.json", config)
        write_json(stage_directory / "dataset.json", dict(directory=str(directory), fingerprint=manifest["fingerprint"], rollout_steps=horizon))
        if resume:
            saved_epoch = torch.load(resume / "manifest.pt", map_location="cpu", weights_only=True)["epoch"]
            if saved_epoch + 1 >= stage["epochs"]:
                model.load_state_dict(torch.load(resume / "best_model_state_dict.pt", map_location="cpu", weights_only=True))
                optimizer.load_state_dict(torch.load(resume / "optimizer.pt", map_location="cpu", weights_only=True))
                records.append(dict(stage=stage, status="already_complete"))
                resume = None
                continue
        if resume is None:
            for group in optimizer.param_groups:
                group["lr"] = settings["learning_rate"]
                group["initial_lr"] = settings["learning_rate"]
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=stage["epochs"])
        trainer = SMFTrainer(model=model, n_epochs=stage["epochs"], device=settings["device"],
                          mixed_precision=False, wandb_log=False, verbose=True)
        print(f"[Train] stage={stage['name']}，rollout={horizon}，epochs={stage['epochs']}", flush=True)
        metrics = trainer.train(train_loader=train_loader, test_loaders={"validation": validation_loader},
                                optimizer=optimizer, scheduler=scheduler, training_loss=loss,
                                eval_losses={"loss": loss, "field_error": FieldMetric()},
                                save_best="validation_loss", save_dir=stage_directory,
                                resume_from_dir=resume)
        records.append(dict(stage=stage, final_metrics={key: float(value) if value is not None else None for key, value in metrics.items()}))
        #下一阶段从验证集最优权重开始，并同时恢复对应的优化器状态。
        model.load_state_dict(torch.load(stage_directory / "best_model_state_dict.pt", map_location=settings["device"], weights_only=True))
        optimizer.load_state_dict(torch.load(stage_directory / "optimizer.pt", map_location=settings["device"], weights_only=True))
        resume = None
        write_json(output_directory / "training_results.json", records)
    if not records:
        raise ValueError("--resume目录名称必须对应training.stages中的一个name")
    print(f"[Train] 完成。检查点：{output_directory}，下一步运行evaluate.py。", flush=True)


if __name__ == "__main__":
    main()
