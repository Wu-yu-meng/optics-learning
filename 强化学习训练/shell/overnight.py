"""按北京时间连续训练，沿用同一模型和经验回放。"""

import argparse
from datetime import datetime, timedelta
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

TZ = ZoneInfo("Asia/Shanghai")
ROOT = Path(__file__).resolve().parents[1]


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temporary.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile", type=Path, default=ROOT / "configs/stage_a.json")
    p.add_argument("--resume", type=Path)
    p.add_argument("--deadline", help="北京时间ISO时间；默认明天12点")
    p.add_argument("--session-dir", type=Path)
    p.add_argument("--device", choices=["cpu", "cuda"])
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    tomorrow = datetime.now(TZ).date() + timedelta(days=1)
    deadline = (
        datetime.fromisoformat(args.deadline)
        if args.deadline
        else datetime.combine(tomorrow, datetime.min.time(), TZ).replace(hour=12)
    )
    if deadline.tzinfo is None:
        deadline = deadline.replace(tzinfo=TZ)
    if deadline.timestamp() <= time.time():
        p.error("截止时间已过")
    profile = json.loads(args.profile.read_text())
    plan = {
        "deadline": deadline.astimezone(TZ).isoformat(),
        "actions_per_block": profile["total_timesteps"],
        "mode": "same model, optimizer and replay; no fresh hyperparameter sweeps",
    }
    print(json.dumps(plan, ensure_ascii=False), flush=True)
    if args.dry_run:
        return
    artifacts = ROOT / "artifacts"
    artifacts.mkdir(exist_ok=True)
    lock = (artifacts / "overnight.lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("已有整晚训练在运行")
    session = (
        args.session_dir or ROOT / "runs" / datetime.now(TZ).strftime("continuous-%Y%m%d-%H%M%S")
    ).resolve()
    session.mkdir(parents=True, exist_ok=False)
    stop_file = session / "STOP"
    write_json(session / "plan.json", plan)
    (artifacts / "latest_overnight.txt").write_text(str(session))
    (artifacts / "overnight.pid").write_text(str(os.getpid()))

    def stop(signum, frame):
        stop_file.touch()

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    resume = args.resume.resolve() if args.resume else None
    summaries = []
    margin = profile.get("stop_margin_seconds", 120)
    while not stop_file.exists() and time.time() < deadline.timestamp() - margin:
        index = len(summaries) + 1
        run = session / f"block_{index:03d}"
        block_profile = {**profile, "seed": profile["seed"] + index - 1}
        profile_path = session / f"profile_{index:03d}.json"
        write_json(profile_path, block_profile)
        command = [
            sys.executable,
            str(ROOT / "shell/train.py"),
            "--profile",
            str(profile_path),
            "--run-dir",
            str(run),
            "--deadline-epoch",
            str(deadline.timestamp()),
            "--stop-file",
            str(stop_file),
        ]
        if args.device:
            command += ["--device", args.device]
        if resume:
            command += ["--resume", str(resume)]
        with (session / f"block_{index:03d}.log").open("w") as log:
            process = subprocess.Popen(
                command, cwd=ROOT.parent, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
            )
            write_json(
                session / "status.json", {**plan, "stage": "training", "pid": process.pid, "run": str(run)}
            )
            stop_started = None
            while process.poll() is None:
                if time.time() >= deadline.timestamp() - margin:
                    stop_file.touch()
                if stop_file.exists() and stop_started is None:
                    stop_started = time.time()
                if time.time() >= deadline.timestamp() or (
                    stop_started is not None and time.time() - stop_started > margin
                ):
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    break
                time.sleep(1)
            code = process.wait()
        report_path = run / "diagnostics/report.json"
        report = json.loads(report_path.read_text()) if report_path.exists() else {}
        summaries.append({"run": str(run), "return_code": code, "report": report})
        write_json(session / "summary.json", summaries)
        resume = run / "diagnostics/latest_model.zip"
        if code or not resume.exists():
            break
    write_json(
        session / "status.json",
        {**plan, "stage": "finished", "blocks": len(summaries), "latest_model": str(resume)},
    )
    print(f"[Continuous] finished: {session}", flush=True)


if __name__ == "__main__":
    main()
