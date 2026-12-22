"""冻结训练参数和仿真配置，调用官方 RL Zoo 的 SAC 训练入口。"""

import argparse
import copy
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime
from zoneinfo import ZoneInfo
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from optics_training.tasks import read_simulation
from optics_training import ENV_ID
from optics_training.protocol import protocol, run_root, verify_model, sensor_spec


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile", type=Path, default=ROOT / "configs/stage_a.json")
    p.add_argument("--steps", type=int, help="本次新增交互次数；每次名义对应2000圈")
    p.add_argument("--run-dir", type=Path)
    p.add_argument("--resume", type=Path, help="diagnostics/latest_model.zip，旁边须有replay_buffer.pkl")
    p.add_argument("--device", choices=["cuda", "cpu"])
    p.add_argument("--no-history", action="store_true", help="独立训练只使用当前帧的对照策略")
    p.add_argument(
        "--early-rejection",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="训练默认启用提前返回；--no-early-rejection 关闭，评估固定全程传播",
    )
    p.add_argument("--no-update-latest", action="store_true", help="保留原可视化默认模型")
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--sac-overrides", type=Path)
    p.add_argument("--deadline-epoch", type=float)
    p.add_argument("--stop-file", type=Path)
    args = p.parse_args()
    profile = json.loads(args.profile.read_text())
    if args.no_history:
        profile["env"]["history_mode"] = "current"
    acceleration = profile["env"].setdefault("early_rejection", {})
    acceleration.setdefault("enabled", True)
    if args.early_rejection is not None:
        acceleration["enabled"] = args.early_rejection
    if args.steps is not None:
        profile["total_timesteps"] = args.steps
    if profile["env"].get("step_rounds") != 2000 or profile["total_timesteps"] <= 0:
        p.error("训练动作数必须为正，每步名义传播2000圈")
    device = args.device or profile.get("device", "cuda")
    source_config = (ROOT.parent / profile["simulation_config"]).resolve()
    source_text = source_config.read_text()
    simulation = read_simulation(source_config)
    run = (
        args.run_dir or ROOT / "runs" / datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S")
    ).resolve()
    run.mkdir(parents=True, exist_ok=False)
    snapshot = run / "simulation_config.json"
    snapshot.write_text(json.dumps(simulation, ensure_ascii=False, indent=2))
    env_kwargs = {
        **profile["env"],
        "simulation_config": str(snapshot),
        "cache_directory": str(ROOT / "artifacts/task_cache"),
    }
    if args.resume:
        args.resume = args.resume.resolve()
        if args.resume.name != "latest_model.zip" or not (args.resume.parent / "metadata.json").is_file():
            p.error("续训需要 v3 检查点目录中的 latest_model.zip 和 metadata.json")

    def freeze_pool(path):
        original = (ROOT / path).resolve()
        if not original.exists():
            raise FileNotFoundError(f"{original}不存在。先运行shell/prepare_tasks.py")
        pool = json.loads(original.read_text())
        for entry in pool["tasks"]:
            config = read_simulation(original.parent / entry["config"])
            if sensor_spec(config) != sensor_spec(simulation):
                p.error(f"任务 {entry['id']} 的 PD 或采样参数与训练配置不一致")
            destination = run / "tasks" / f"{entry['id']}.json"
            destination.parent.mkdir(exist_ok=True)
            destination.write_text(json.dumps(config, ensure_ascii=False, indent=2))
            entry["config"] = f"tasks/{entry['id']}.json"
        destination = run / "task_manifest.json"
        destination.write_text(json.dumps(pool, ensure_ascii=False, indent=2))
        return str(destination)

    if env_kwargs.get("task_manifest"):
        env_kwargs["task_manifest"] = freeze_pool(env_kwargs["task_manifest"])
    eval_kwargs = copy.deepcopy(env_kwargs)
    eval_kwargs.update(profile.get("evaluation_env", {}))
    if eval_kwargs.get("task_manifest") and not Path(eval_kwargs["task_manifest"]).is_absolute():
        eval_kwargs["task_manifest"] = env_kwargs.get("task_manifest") or freeze_pool(
            eval_kwargs["task_manifest"]
        )
    eval_kwargs["early_rejection"] = {"enabled": False}
    interface = protocol(env_kwargs)
    if protocol(eval_kwargs) != interface:
        p.error("训练和评估的观测与动作协议不一致")
    hyperparameters = yaml.safe_load((ROOT / "configs/sac.yml").read_text())
    parameters = hyperparameters[ENV_ID]
    parameters.update(profile.get("sac", {}))
    if args.sac_overrides:
        parameters.update(json.loads(args.sac_overrides.read_text()))
    step_offset = 0
    resume_state = None
    initial_policy_source = str(run / "diagnostics/initial_model.zip")
    if args.resume:
        args.resume = args.resume.resolve()
        if not args.resume.is_file() or not (args.resume.parent / "replay_buffer.pkl").is_file():
            p.error("续训需要模型zip及同目录的replay_buffer.pkl")
        verify_model(args.resume, interface)
        previous = json.loads((args.resume.parent / "metadata.json").read_text())
        if previous["protocol"] != interface or previous["buffer_size"] != parameters["buffer_size"]:
            p.error("模型和回放的接口或容量不一致")
        step_offset = previous["cumulative_steps"]
        resume_state = {k: previous[k] for k in ("gradient_updates", "buffer_pos", "buffer_full")}
        parent_manifest = run_root(args.resume) / "manifest.json"
        if parent_manifest.exists():
            initial_policy_source = json.loads(parent_manifest.read_text()).get(
                "initial_policy_source", str(args.resume.parent / "initial_model.zip")
            )
        parameters["learning_starts"] = max(0, parameters["learning_starts"] - step_offset)
    # 续训从新回合开始，换用新种子以免重复首批随机设备。
    run_seed = (profile["seed"] + step_offset) % (2**32)
    parameters["n_timesteps"] = profile["total_timesteps"]
    parameters["env_kwargs"] = env_kwargs
    parameters["callback"] = [
        {
            "optics_training.callbacks.TrainingMetricsCallback": {
                "output_directory": str(run / "diagnostics"),
                "evaluation_kwargs": eval_kwargs,
                "evaluation": profile.get("evaluation", {}),
                "deadline_epoch": args.deadline_epoch,
                "stop_file": str(args.stop_file.resolve()) if args.stop_file else None,
                "stop_margin_seconds": profile.get("stop_margin_seconds", 120),
                "step_offset": step_offset,
                "checkpoint_freq": profile.get("checkpoint_freq", 250),
                "interface": interface,
                "resume_state": resume_state,
            }
        }
    ]
    hyperparameters_path = run / "sac.yml"
    hyperparameters_path.write_text(yaml.safe_dump(hyperparameters, sort_keys=False))
    (run / "environment.json").write_text(json.dumps(env_kwargs, ensure_ascii=False, indent=2))
    (run / "evaluation_environment.json").write_text(json.dumps(eval_kwargs, ensure_ascii=False, indent=2))
    (run / "preprocessing.json").write_text(
        json.dumps(env_kwargs["preprocessing"], ensure_ascii=False, indent=2)
    )
    upstream = ROOT / "rl-baselines3-zoo"
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=upstream, text=True).strip()
    command = [
        sys.executable,
        str(upstream / "train.py"),
        "--algo",
        "sac",
        "--env",
        ENV_ID,
        "--gym-packages",
        "optics_training",
        "--conf-file",
        str(hyperparameters_path),
        "--seed",
        str(run_seed),
        "--device",
        device,
        "--num-threads",
        "1",
        "--eval-freq",
        "-1",
        "--log-interval",
        "1",
        "--vec-env",
        "dummy",
        "--log-folder",
        str(run / "zoo"),
        "--tensorboard-log",
        str(run / "tensorboard"),
    ]
    if args.resume:
        command += ["--trained-agent", str(args.resume)]
    manifest = {
        "profile": profile,
        "protocol": interface,
        "run_seed": run_seed,
        "training_sources": {
            file.name: hashlib.sha256(file.read_bytes()).hexdigest()
            for file in (ROOT / "optics_training").glob("*.py")
        },
        "upstream": "https://github.com/DLR-RM/rl-baselines3-zoo",
        "upstream_commit": commit,
        "python": sys.executable,
        "command": command,
        "source_config": str(source_config),
        "source_config_sha256": hashlib.sha256(source_text.encode()).hexdigest(),
        "sample_size": simulation["basic_config"]["init_gauss_optical_field"]["sample_size"],
        "sample_stride_fs": simulation["basic_config"]["init_gauss_optical_field"]["sample_stride_fs"],
        "resume": str(args.resume) if args.resume else None,
        "step_offset": step_offset,
        "device": device,
        "deadline_epoch": args.deadline_epoch,
        "initial_policy_source": initial_policy_source,
        "versions": {
            name: importlib.metadata.version(name)
            for name in (
                "stable-baselines3",
                "gymnasium",
                "rl_zoo3",
                "torch",
                "numpy",
                "tensorboard",
                "scipy",
            )
        },
    }
    (run / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(
        f"[LaserRL] run={run}\n[LaserRL] N={manifest['sample_size']} K=2000 actions={profile['total_timesteps']} device={device}",
        flush=True,
    )
    if args.prepare_only:
        return
    if device == "cuda":
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA版PyTorch尚不可用，请先运行shell/setup.sh")
    (ROOT / "artifacts").mkdir(exist_ok=True)
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT) + os.pathsep + environment.get("PYTHONPATH", "")
    environment.update(PYTHONUNBUFFERED="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with (run / "console.log").open("w") as log:
        process = subprocess.Popen(
            command,
            cwd=upstream,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        (run / "trainer.pid").write_text(str(process.pid))
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            code = process.wait()
        except KeyboardInterrupt:
            process.send_signal(2)
            process.wait()
            raise
    if code:
        raise SystemExit(code)
    if not args.no_update_latest and (run / "diagnostics/latest_model.zip").exists():
        (ROOT / "artifacts/latest_run.txt").write_text(str(run))
    print(f"[LaserRL] finished: {run / 'diagnostics/report.json'}", flush=True)


if __name__ == "__main__":
    main()
