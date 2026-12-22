"""任一现有训练结束后启动固定双折射训练，可再顺序排入一组后续训练。"""

import argparse
from datetime import datetime
import fcntl
import json
from pathlib import Path
import shutil
import subprocess
import time
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]


def process_token(pid):
    """用进程启动时间识别同一个任务，避免结束后的 PID 被其他程序复用。"""
    try:
        fields = (Path("/proc") / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()
    except FileNotFoundError:
        return None
    return None if fields[0] == "Z" else fields[19]


def write_state(path, **values):
    values["updated_at"] = datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(values, ensure_ascii=False, indent=2))
    pending.replace(path)


def launch(profile_path, profile, trigger):
    stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S")
    variant = "fixed_birefringence" if profile["env"]["randomize_epc_response"] else "fixed_both"
    tag = variant.replace("_", "-")
    run = ROOT / "runs" / f"sac-v3-5k-{tag}-{stamp}"
    log = ROOT / "artifacts" / f"sac-v3-5k-{tag}-{stamp}.log"
    command = [
        str(ROOT.parent / "build/rl-training-venv/bin/python"),
        "-u",
        str(ROOT / "shell/train.py"),
        "--profile",
        str(profile_path),
        "--steps",
        str(profile["total_timesteps"]),
        "--device",
        profile["device"],
        "--run-dir",
        str(run),
        "--stop-file",
        str(run / "STOP"),
    ]
    if shutil.which("systemd-inhibit"):
        command = [
            "systemd-inhibit",
            "--what=sleep:idle",
            "--mode=block",
            "--who=OpticsSAC",
            "--why=Optical cavity SAC fixed birefringence training",
            *command,
        ]
    with log.open("w") as stream:
        child = subprocess.Popen(
            command,
            cwd=ROOT.parent,
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    metadata = {
        "launcher_pid": child.pid,
        "process_start_token": process_token(child.pid),
        "run_directory": str(run),
        "log": str(log),
        "profile": str(profile_path),
        "total_timesteps": profile["total_timesteps"],
        "device": profile["device"],
        "resume": None,
        "randomize_birefringence": profile["env"]["randomize_birefringence"],
        "randomize_epc_response": profile["env"]["randomize_epc_response"],
        "early_rejection": profile["env"]["early_rejection"]["enabled"],
        "triggered_by": trigger,
        "command": command,
    }
    path = ROOT / "artifacts" / f"training_5k_{variant}_background.json"
    path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2))
    (ROOT / "artifacts" / f"latest_training_5k_{variant}.txt").write_text(str(run))
    # 确认训练入口已创建实际训练子进程，再将监听状态记为已触发。
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        if child.poll() is not None:
            raise RuntimeError(f"新训练提前退出，查看日志 {log}")
        if (run / "trainer.pid").exists() and (run / "diagnostics/status.json").exists():
            return metadata
        time.sleep(1)
    raise RuntimeError(f"新训练尚未写出启动状态，查看日志 {log}")


def wait_for_any(jobs, poll_seconds):
    """等待当前阶段任一指定任务退出，再将名额用于队列中的下一任务。"""
    while True:
        for job in jobs:
            token = process_token(job["launcher_pid"])
            if token is None or token != job["process_start_token"]:
                return job
        time.sleep(poll_seconds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--watch",
        nargs="+",
        type=Path,
        default=[
            ROOT / "artifacts/training_5k_background.json",
            ROOT / "artifacts/training_5k_fixed_epc_background.json",
        ],
    )
    parser.add_argument("--profile", type=Path, default=ROOT / "configs/train_5k.json")
    parser.add_argument("--then-profile", type=Path, help="第一组后续训练结束后，再启动此配置的训练")
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--poll-seconds", type=float, default=30)
    parser.add_argument("--state", type=Path, default=ROOT / "artifacts/after_any_training.json")
    parser.add_argument("--dry-run", action="store_true", help="显示监听目标和下一任务配置，不启动任务")
    args = parser.parse_args()
    if args.steps <= 0 or args.poll_seconds <= 0:
        parser.error("训练步数和检查间隔必须为正")
    profile = json.loads(args.profile.read_text())
    profile["total_timesteps"] = args.steps
    profile["env"]["randomize_birefringence"] = False
    target_profile = ROOT / "configs/train_5k_fixed_birefringence.json"
    plan = [(target_profile, profile)]
    if args.then_profile:
        following = json.loads(args.then_profile.read_text())
        following["total_timesteps"] = args.steps
        following["env"]["randomize_birefringence"] = False
        plan.append((ROOT / "configs/train_5k_fixed_both.json", following))
    jobs = []
    for path in args.watch:
        metadata = json.loads(path.read_text())
        jobs.append(
            {
                "metadata_file": str(path.resolve()),
                "launcher_pid": metadata["launcher_pid"],
                "run_directory": metadata["run_directory"],
                "process_start_token": process_token(metadata["launcher_pid"]),
            }
        )
    if args.dry_run:
        print(json.dumps({"watch": jobs, "queue": [p for _, p in plan]}, ensure_ascii=False, indent=2))
        return
    args.state.parent.mkdir(parents=True, exist_ok=True)
    with args.state.with_suffix(".lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("监听器已在运行")
        previous = json.loads(args.state.read_text()) if args.state.exists() else {}
        if previous.get("state") == "launched":
            print("本次监听已经启动过后续训练，不重复启动", flush=True)
            return
        for path, config in plan:
            path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n")
        launched = previous.get("launched_trainings", [])
        # 监听器重新启动时接着等待已启动的任务，避免把第一组重复开一遍。
        if launched:
            last = launched[-1]
            jobs = [
                {
                    "launcher_pid": last["launcher_pid"],
                    "run_directory": last["run_directory"],
                    "process_start_token": last["process_start_token"],
                }
            ]
        try:
            for index in range(len(launched), len(plan)):
                path, config = plan[index]
                write_state(
                    args.state,
                    state="waiting" if index == 0 else "waiting_followup",
                    watch=jobs,
                    next_profile=str(path),
                    queue=[str(p) for p, _ in plan[index:]],
                    launched_trainings=launched,
                )
                print(f"[Watcher] waiting for any of {len(jobs)} jobs; next_profile={path}", flush=True)
                trigger = wait_for_any(jobs, args.poll_seconds)
                write_state(
                    args.state,
                    state="launching",
                    watch=jobs,
                    triggered_by=trigger,
                    launched_trainings=launched,
                )
                metadata = launch(path, config, trigger)
                launched.append(metadata)
                jobs = [
                    {
                        "launcher_pid": metadata["launcher_pid"],
                        "run_directory": metadata["run_directory"],
                        "process_start_token": metadata["process_start_token"],
                    }
                ]
                print(f"[Watcher] launched {metadata['run_directory']}", flush=True)
            write_state(
                args.state,
                state="launched",
                watch=jobs,
                launched_trainings=launched,
                next_training=launched[-1],
            )
        except BaseException as error:
            write_state(args.state, state="error", watch=jobs, error=repr(error), launched_trainings=launched)
            raise


if __name__ == "__main__":
    main()
