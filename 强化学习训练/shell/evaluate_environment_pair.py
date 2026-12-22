"""复用完整传播评估器，在训练原始环境和随机双折射环境各搜索一回合。"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "build/workspace/python"))
from optics_training.protocol import inference_protocol
from optics_training.search_evaluation import initialize_worker, evaluate_task, analyze_suite, save_json
from optics_training.tasks import TaskSampler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--seed", type=int, default=2026122300)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    model = (args.model or run / "diagnostics/latest_model.zip").resolve()
    spec = inference_protocol(model)
    environment = json.loads((run / "environment.json").read_text())
    stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S")
    output = (args.output or run / f"environment-pair-{stamp}").resolve()
    (output / "tasks").mkdir(parents=True, exist_ok=False)
    # 同一种子抽取相同的噪声强度，两个回合只改变双折射开关。
    sampler = TaskSampler(environment["simulation_config"], environment["cache_directory"],
                          domain=environment.get("domain"))
    config, noise = sampler.sample(args.seed)
    method = {"id": "noise_only_1000", "name": "新训练1000步模型", "model": str(model),
              "sha256": hashlib.sha256(model.read_bytes()).hexdigest()}
    tasks = []
    for domain, label, randomized in (("baseline", "原始训练环境", False),
                                      ("birefringence", "随机双折射", True)):
        folder = output / "tasks" / domain
        folder.mkdir()
        task = {"id": domain, "domain": domain, "label": label, "seed": args.seed,
                "config": str(config), "output": str(folder), "budget": spec["episode_steps"],
                "warmup_rounds": spec["warmup_rounds"], "birefringence_randomized": randomized,
                "epc_randomized": False, "physical_task": None, "physical_factors": {},
                "noise": noise, "methods": [method], "diagnostics": spec["diagnostics"],
                "digital_levels": spec["digital_levels"]}
        save_json(folder / "task.json", task)
        tasks.append(task)
    save_json(output / "manifest.json", {"suite": "environment_pair", "methods": [method],
              "tasks": tasks, "budget": spec["episode_steps"], "episodes_per_domain_method": 1,
              "max_workers": 2, "early_rejection": False, "rounds_per_action": 2000,
              "deterministic": False, "noise": noise, "created_at": stamp})
    save_json(output / "status.json", {"stage": "running", "completed_episodes": 0, "expected_episodes": 2})
    print(f"[Pair] output={output} model={model} seed={args.seed}", flush=True)
    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    # 每个子进程复用已有的模型控制器和物理评估循环，不调用保持及重放分支。
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context("spawn"),
                             initializer=initialize_worker, initargs=([method], False, "cpu")) as pool:
        futures = [pool.submit(evaluate_task, task) for task in tasks]
        for future in as_completed(futures):
            try:
                future.result()
            except Exception as error:
                (output / "STOP").touch()
                save_json(output / "status.json", {"stage": "failed", "error": repr(error)})
                raise
            summary = analyze_suite(output, plots=False)
            save_json(output / "status.json", {"stage": "running", "completed_episodes": summary["completed_episodes"],
                      "expected_episodes": 2})
    lines = ["# 新模型的两种环境搜索结果", "", f"模型：{model}", "",
             f"种子：{args.seed}；每环境1回合，每回合32步，每步完整2000圈，预演化200圈。",
             "EPC响应固定，噪声分布沿用本轮训练设置；随机双折射在回合开始抽取一次。", "",
             "| 环境 | 候选命中 | 首次候选步数 | 每候选动作开销 | 候选出现步数 |",
             "|---|---:|---:|---:|---|"]
    for task in tasks:
        episode = json.loads((Path(task["output"]) / method["id"] / "episode.json").read_text())
        cost = episode["search_steps"] / episode["candidate_hits"] if episode["candidate_hits"] else None
        lines.append(f"| {task['label']} | {episode['candidate_hits']}/32 | {episode['first_candidate_step']} | "
                     f"{cost if cost is not None else '—'} | {episode['candidate_steps']} |")
    (output / "README.md").write_text("\n".join(lines) + "\n")
    save_json(output / "status.json", {"stage": "completed", "completed_episodes": 2, "expected_episodes": 2})
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
