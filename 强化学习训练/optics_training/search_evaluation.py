"""四个冻结模型与随机搜索的五域配对评估，完整传播且最多并行三个进程。"""

from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime
import hashlib
import html
import json
import multiprocessing
import os
from pathlib import Path
import time
from zoneinfo import ZoneInfo

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from .controller import PolicyController
from .observations import target_control
from .pd import pulse_diagnostics
from .protocol import inference_protocol, sensor_spec
from .tasks import EPCResponse, cached_config, read_simulation

ROOT = Path(__file__).resolve().parents[1]
DOMAINS = (
    ("baseline", "初始环境", False, False, False),
    ("birefringence", "随机双折射", True, False, False),
    ("epc", "随机EPC映射", False, True, False),
    ("both", "双随机化", True, True, False),
    ("physical", "双随机化及物理参数", True, True, True),
)
CONTROLLERS = {}


def save_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def jones_retarder(orientation_deg, phase_deg, symmetric=False):
    """严格使用 C++ EPC 和扰动器的转轴及相位约定。"""
    theta, phase = np.deg2rad([orientation_deg, phase_deg])
    c, s = np.cos(theta), np.sin(theta)
    rotation = np.array([[c, s], [-s, c]])
    delay = np.diag(np.exp(1j * np.array([-.5, .5]) * phase)) if symmetric else np.diag([1, np.exp(1j * phase)])
    return rotation.T @ delay @ rotation


def epc_jones(retarders, phases):
    matrix = np.eye(2, dtype=complex)
    for retarder, phase in zip(retarders, phases):
        matrix = jones_retarder(retarder["orientation_deg"], phase) @ matrix
    return matrix


PAULI = np.array([[[1, 0], [0, -1]], [[0, 1], [1, 0]], [[0, -1j], [1j, 0]]], dtype=complex)


def jones_rotation(matrix):
    """Jones 映射到庞加莱球旋转，去掉对偏振没有影响的整体相位。"""
    return np.array([[.5 * np.trace(a @ matrix @ b @ matrix.conj().T).real for b in PAULI] for a in PAULI])


def encode_matrix(matrix):
    return {"real": matrix.real.tolist(), "imag": matrix.imag.tolist()}


def decode_matrix(value):
    return np.array(value["real"]) + 1j * np.array(value["imag"])


def matrix_dispersion(matrices):
    """采用 SciPy SO(3) 相对旋转角衡量完整偏振变换，单位为度。"""
    if not matrices:
        return {"unique_jones_settings": 0, "mean_pairwise_rotation_deg": None}
    rotations = np.array([jones_rotation(matrix) for matrix in matrices])
    unique = np.unique(np.round(rotations.reshape(-1, 9), 10), axis=0)
    # 1e-10 的舍入仅消除浮点计算误差，不使用人为的锁模状态聚类半径。
    distance = []
    values = Rotation.from_matrix(rotations)
    for i in range(len(rotations) - 1):
        distance.extend(np.rad2deg((values[i].inv() * values[i+1:]).magnitude()).tolist())
    return {"unique_jones_settings": len(unique), "mean_pairwise_rotation_deg": float(np.mean(distance)) if distance else None}


def initialize_worker(methods, deterministic, device):
    import optics_rl

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    optics_rl.set_num_threads(4)
    for method in methods:
        if method["id"] != "random":
            CONTROLLERS[method["id"]] = PolicyController(method["model"], device=device, deterministic=deterministic)


def evaluate_task(task):
    import optics_rl

    folder = Path(task["output"])
    progress = folder / "status.json"
    stop_file = folder.parents[1] / "STOP"
    if stop_file.exists():
        return []
    response = EPCResponse(np.random.default_rng(np.random.SeedSequence([task["seed"], 19])), task["epc_randomized"])
    config = read_simulation(task["config"])
    epc = next(e for e in config["elements"] if e["name"] == config["reinforcement_learning"]["epc"])
    retarders = sorted(epc["parameters"]["retarders"], key=lambda value: value["ID"])
    enabled = {e["name"]: e["parameters"].get("enabled", True) for e in config["elements"] if e["type"] == "RandomBirefringence"}
    initial_digest = None
    completed = []
    started = time.perf_counter()
    with optics_rl.RLBridge(task["config"]) as bridge:
        for method in task["methods"]:
            if stop_file.exists():
                save_json(progress, {"stage": "cancelled", "completed_episodes": len(completed)})
                return completed
            method_folder = folder / method["id"]
            method_folder.mkdir(exist_ok=True)
            torch.manual_seed(task["seed"])
            rng = np.random.default_rng(np.random.SeedSequence([task["seed"], 893]))
            controller = CONTROLLERS.get(method["id"])
            if controller:
                controller.reset()
            control = np.zeros(4)
            phase = response.phases(control)
            reset_result = bridge.reset(task["seed"], task["birefringence_randomized"])
            measurement = bridge.step(phase.tolist(), task["warmup_rounds"])
            digest = hashlib.sha256(np.asarray(measurement["signal"]).tobytes()).hexdigest()
            if initial_digest is None:
                initial_digest = digest
            if digest != initial_digest:
                raise RuntimeError(f"{task['id']} 的配对初始 PD 不一致")
            perturbation = np.eye(2, dtype=complex)
            birefringence = reset_result["birefringence_settings"]
            for item in birefringence:
                if enabled.get(item["element_name"], False):
                    perturbation = jones_retarder(item["orientation_deg"], item["delta_phase_deg"], True) @ perturbation
            metadata = {"task": task, "method": method, "epc_response": response.descriptor(),
                        "birefringence": birefringence, "birefringence_jones": encode_matrix(perturbation),
                        "initial_pd_sha256": digest, "early_rejection": False}
            save_json(method_folder / "metadata.json", metadata)
            initial_candidate = pulse_diagnostics(measurement["signal"], **task["diagnostics"])["pulse_candidate"]
            waveforms = [np.asarray(measurement["signal"], dtype=np.float32)]
            waveform_steps = [0]
            rows, matrices = [], []
            method_started = time.perf_counter()
            with (method_folder / "steps.jsonl").open("w") as stream:
                for step in range(1, task["budget"] + 1):
                    if stop_file.exists():
                        save_json(progress, {"stage": "cancelled", "completed_episodes": len(completed), "partial_step": step-1})
                        return completed
                    step_started = time.perf_counter()
                    previous = control.copy()
                    if controller:
                        # 只把数字控制值和 PD 给网络，映射后的物理相位不进入观测。
                        decision = controller.infer_control(measurement["signal"], control)
                        if decision["done"]:
                            raise RuntimeError("模型预算早于评估预算耗尽")
                        if decision["step"]!=step:
                            raise RuntimeError("模型历史观测在回合内被意外重置")
                        control = np.asarray(decision["control"])
                        action = decision["action"]
                    else:
                        action = rng.uniform(-1, 1, 4)
                        control = target_control(action, task["digital_levels"])
                        action = action.tolist()
                    phase = response.phases(control)
                    matrix = epc_jones(retarders, phase)
                    measurement = bridge.step(phase.tolist(), 2000)
                    if measurement["advanced_rounds"] != 2000:
                        raise RuntimeError("评估每个动作必须完整演化2000圈")
                    metrics = pulse_diagnostics(measurement["signal"], **task["diagnostics"])
                    matrices.append(matrix)
                    row = {"domain": task["domain"], "method": method["id"], "seed": task["seed"], "step": step,
                           "control": control.tolist(), "action": action, "executed_increment": (control-previous).tolist(),
                           "phases_deg": phase.tolist(), "epc_jones": encode_matrix(matrix),
                           "epc_rotation_vector_deg": Rotation.from_matrix(jones_rotation(matrix)).as_rotvec(degrees=True).tolist(),
                           "birefringence_epc_jones": encode_matrix(perturbation @ matrix),
                           "candidate": bool(metrics["pulse_candidate"]), **metrics,
                           "optical_statistics": measurement["optical_statistics"], "computed_rounds": 2000,
                           "loop_count": measurement["loop_count"], "step_seconds": time.perf_counter()-step_started}
                    rows.append(row)
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                    stream.flush()
                    if row["candidate"]:
                        waveforms.append(np.asarray(measurement["signal"], dtype=np.float32))
                        waveform_steps.append(step)
                    save_json(progress, {"stage": "running", "pid": os.getpid(), "method": method["id"], "step": step,
                                         "completed_episodes": len(completed), "completed_actions": len(completed)*task["budget"]+step})
                    print(f"[Suite] {task['id']} {method['id']} {step}/{task['budget']} candidate={row['candidate']}", flush=True)
            candidates = [row for row in rows if row["candidate"]]
            candidate_matrices = [matrix for matrix, row in zip(matrices, rows) if row["candidate"]]
            from shell.compare_candidate_search import parameter_dispersion

            episode = {"domain": task["domain"], "method": method["id"], "seed": task["seed"],
                       "success": bool(candidates), "initial_candidate": initial_candidate,
                       "first_candidate_step": candidates[0]["step"] if candidates else None,
                       "search_steps": task["budget"], "candidate_hits": len(candidates),
                       "candidate_steps": [row["step"] for row in candidates],
                       "candidate_phases_deg": [row["phases_deg"] for row in candidates],
                       "dispersion": parameter_dispersion([row["phases_deg"] for row in candidates]),
                       "candidate_matrix_dispersion": matrix_dispersion(candidate_matrices),
                       "all_matrix_dispersion": matrix_dispersion(matrices),
                       "search_seconds": time.perf_counter()-method_started,
                       "simulated_rounds": task["warmup_rounds"]+2000*task["budget"],
                       "initial_pd_sha256": digest, "result_directory": str(method_folder)}
            if waveform_steps[-1] != task["budget"]:
                waveforms.append(np.asarray(measurement["signal"], dtype=np.float32))
                waveform_steps.append(task["budget"])
            np.savez_compressed(method_folder / "waveforms.npz", signal=np.stack(waveforms), steps=waveform_steps,
                                sample_stride_s=measurement["sample_stride_s"], start_time_s=measurement["start_time_s"])
            save_json(method_folder / "episode.json", episode)
            completed.append(episode)
        save_json(progress, {"stage": "completed", "completed_episodes": len(completed),
                             "completed_actions": len(completed)*task["budget"], "seconds": time.perf_counter()-started})
    return completed


def collect_episodes(output):
    return [json.loads(path.read_text()) for path in sorted((output / "tasks").glob("*/*/episode.json"))]


def analyze_suite(output, plots=True):
    import csv
    from shell.compare_candidate_search import summarize

    manifest = json.loads((output / "manifest.json").read_text())
    episodes = collect_episodes(output)
    summary = {"budget": manifest["budget"], "completed_episodes": len(episodes),
               "expected_episodes": len(manifest["tasks"])*len(manifest["methods"]), "domains": {}}
    csv_rows = []
    for domain, label, *_ in DOMAINS:
        selected = [row for row in episodes if row["domain"] == domain]
        group = summarize(selected, manifest["budget"])
        group["label"] = label
        for method, values in group["methods"].items():
            method_rows = [row for row in selected if row["method"] == method]
            distances = [row["candidate_matrix_dispersion"]["mean_pairwise_rotation_deg"] for row in method_rows
                         if row["candidate_matrix_dispersion"]["mean_pairwise_rotation_deg"] is not None]
            values["sum_episode_unique_jones_settings"] = sum(row["candidate_matrix_dispersion"]["unique_jones_settings"] for row in method_rows)
            values["mean_episode_candidate_rotation_deg"] = float(np.mean(distances)) if distances else None
            csv_rows.append({"domain": domain, "method": method, **{key: values[key] for key in
                ("episodes", "success_rate", "candidate_hits", "total_search_steps", "candidate_hit_rate", "mean_first_steps_capped",
                 "mean_steps_success", "actions_per_candidate_hit", "sum_episode_unique_jones_settings", "mean_episode_candidate_rotation_deg")}})
        summary["domains"][domain] = group
    save_json(output / "summary.json", summary)
    if csv_rows:
        with (output / "summary.csv").open("w") as file:
            writer = csv.DictWriter(file, fieldnames=csv_rows[0].keys())
            writer.writeheader()
            writer.writerows(csv_rows)
    if plots and episodes:
        plot_suite(output, manifest, episodes, summary)
    return summary


def plot_suite(output, manifest, episodes, summary):
    import csv
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    from matplotlib.lines import Line2D

    plt.rcParams.update({"font.sans-serif": ["Noto Sans CJK JP", "DejaVu Sans"], "axes.unicode_minus": False})
    methods = manifest["methods"]
    all_steps=[]
    for episode in episodes:
        all_steps.extend(json.loads(line) for line in (Path(episode["result_directory"])/"steps.jsonl").read_text().splitlines())
    fields=["domain","method","seed","step","candidate","computed_rounds","peak_snr","pulse_count"]
    fields += [f"control_{i+1}" for i in range(4)]+[f"phase_{i+1}_deg" for i in range(4)]
    fields += [f"J_{i}{j}_{part}" for i in range(2) for j in range(2) for part in ("real","imag")]
    for filename,candidates_only in (("all_matrices.csv",False),("candidate_matrices.csv",True)):
        with (output/filename).open("w") as file:
            writer=csv.DictWriter(file,fieldnames=fields)
            writer.writeheader()
            for row in all_steps:
                if candidates_only and not row["candidate"]:
                    continue
                flat={key:row[key] for key in fields[:8]}
                flat.update({f"control_{i+1}":row["control"][i] for i in range(4)})
                flat.update({f"phase_{i+1}_deg":row["phases_deg"][i] for i in range(4)})
                flat.update({f"J_{i}{j}_{part}":row["epc_jones"][part][i][j] for i in range(2) for j in range(2) for part in ("real","imag")})
                writer.writerow(flat)
    colors = dict(zip([m["id"] for m in methods], plt.get_cmap("tab10").colors))
    images = []
    for metric, ylabel, name in (("mean_cumulative_candidates", "每回合平均累计候选数", "candidate_progress"),
                                  ("success_curve", "前k步内找到过候选的回合占比", "first_hit")):
        figure, axes = plt.subplots(2, 3, figsize=(14, 8), layout="constrained")
        for ax, (domain, label, *_) in zip(axes.flat, DOMAINS):
            for method in methods:
                value = summary["domains"][domain]["methods"].get(method["id"])
                if value:
                    y = value[metric]
                    if metric=="success_curve":
                        # 每个回合只在首次命中时贡献一次，因此采用阶梯曲线。
                        jumps=np.flatnonzero(np.diff(y,prepend=y[0])>0).tolist()
                        ax.step(np.arange(len(y)),y,where="post",label=method["name"],color=colors[method["id"]],
                                marker="o",markevery=jumps,markersize=4)
                    else:
                        ax.plot(np.arange(1,len(y)+1),y,label=method["name"],color=colors[method["id"]])
            ax.set(title=label, xlabel="完整搜索动作数", ylabel=ylabel)
            ax.grid(alpha=.25)
            if metric == "success_curve":
                ax.set_ylim(-.02, 1.05)
                ax.set_yticks(np.linspace(0,1,manifest["episodes_per_domain_method"]+1))
                ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=1))
                ax.set_xlabel("搜索到第k步（每回合最多32步）")
        axes.flat[-1].axis("off")
        handles, labels = axes.flat[0].get_legend_handles_labels()
        axes.flat[-1].legend(handles, labels, loc="center")
        figure.savefig(output / f"{name}.png", dpi=140)
        plt.close(figure)
        images.append(f"{name}.png")
    for domain, label, *_ in DOMAINS:
        figure = plt.figure(figsize=(15, 10), layout="constrained")
        for index, method in enumerate(methods):
            ax = figure.add_subplot(2,3,index+1,projection="3d")
            records = [row for row in all_steps if row["domain"]==domain and row["method"]==method["id"]]
            for candidate, marker, alpha in ((False, "o", .85), (True, "*", 1.0)):
                values = np.array([r["epc_rotation_vector_deg"] for r in records if r["candidate"] == candidate]).reshape(-1, 3)
                if len(values):
                    ax.scatter(*values.T,marker=marker,alpha=alpha,s=110 if candidate else 34,depthshade=False,
                               linewidths=.5 if candidate else .35,edgecolors="#171c22",
                               color=colors[method["id"]] if candidate else "#3f4854")
            hits=sum(r['candidate'] for r in records)
            ax.set(title=f"{method['name']}\n未命中 {len(records)-hits} 次 / 候选 {hits} 次",
                   xlabel="S1 / 度", ylabel="S2 / 度", zlabel="S3 / 度",
                   xlim=(-180,180), ylim=(-180,180), zlim=(-180,180))
            ax.set_xticks([-150,-75,0,75,150]);ax.set_yticks([-150,-75,0,75,150]);ax.set_zticks([-150,-75,0,75,150])
            ax.tick_params(labelsize=8,pad=1)
        legend=figure.add_subplot(2,3,6)
        legend.axis("off")
        legend.legend(handles=[Line2D([],[],marker="o",linestyle="",color="#3f4854",markersize=8,label="深灰圆点：未命中候选"),
                               Line2D([],[],marker="*",linestyle="",color="#2776b5",markeredgecolor="#171c22",markersize=13,label="彩色星号：命中候选")],loc="upper left",fontsize=12)
        legend.text(.05,.55,"每个点代表一次 EPC 设置对应的偏振变换。\nS1、S2、S3 为旋转向量分量。\n相同变换的点会重合。",fontsize=11,transform=legend.transAxes,linespacing=1.8)
        figure.suptitle(f"{label}：EPC Jones 矩阵的旋转向量")
        filename=f"jones_{domain}.png"
        figure.savefig(output / filename,dpi=140,bbox_inches="tight",pad_inches=.2)
        plt.close(figure)
        images.append(filename)
    lines=["# 五类环境的完整32步配对评估", "", f"已完成 {len(episodes)}/{summary['expected_episodes']} 个回合。每步完整传播2000圈，提前返回关闭。", ""]
    for domain, label, *_ in DOMAINS:
        lines += [f"## {label}", "", "| 方法 | 回合数 | 候选/动作 | 命中率 | 首次命中率 | 首次步数（失败按预算计） | 每候选动作开销 | 候选矩阵平均距离/度 |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for method in methods:
            values=summary["domains"][domain]["methods"].get(method["id"])
            if values:
                number=lambda x: "—" if x is None else f"{x:.2f}"
                lines.append(f"| {method['name']} | {values['episodes']} | {values['candidate_hits']}/{values['total_search_steps']} | {values['candidate_hit_rate']:.1%} | {values['success_rate']:.1%} | {values['mean_first_steps_capped']:.2f} | {number(values['actions_per_candidate_hit'])} | {number(values['mean_episode_candidate_rotation_deg'])} |")
        lines.append("")
    lines += ["首次命中图：横轴为搜索到第k步，纵轴为截至该步曾命中过候选的回合数÷总回合数。每方法3回合，所以每成功一个回合上升33.3个百分点。之后候选消失也不会下降，重复命中不会再次抬高这条曲线。它衡量首次找到候选的速度；累计候选图衡量找到的数量。", "", "三维图：每个点代表一次EPC控制设置对应的偏振变换，深灰实心圆点为未命中，彩色星号为候选。三个坐标为偏振旋转向量分量，并非三路EPC电压。", "", "矩阵距离使用 SO(3) 相对旋转角，忽略 Jones 整体相位。三维旋转向量用于显示，距离统计不使用图中的欧氏距离。", "", "各方法并行运行时墙钟耗时会受资源共享影响，搜索开销以动作数统计。初始帧不计入命中数，候选检出后继续搜索，不额外进行保持或重放。", ""]
    lines.extend(f"![{name}]({name})\n" for name in images)
    (output / "README.md").write_text("\n".join(lines))
    # HTML 使用相对图片路径，可直接在本机浏览器打开，不依赖外部网页服务。
    body=["<!doctype html><meta charset='utf-8'><title>五域搜索评估</title><style>body{max-width:1500px;margin:32px auto;font:16px sans-serif}img{width:100%}pre{white-space:pre-wrap}</style>",
          "<h1>四个模型与随机搜索：五类环境评估</h1>", f"<p>完成 {len(episodes)}/{summary['expected_episodes']} 回合，提前返回关闭。</p>",
          "<p><a href='README.md'>统计表与指标说明</a> · <a href='summary.csv'>CSV</a> · <a href='summary.json'>JSON</a></p>",
          "<pre>"+html.escape("\n".join(lines[:next((i for i,line in enumerate(lines) if line.startswith('![')),len(lines))]))+"</pre>"]
    body.extend(f"<img src='{image}' alt='{image}'>" for image in images)
    (output / "report.html").write_text("\n".join(body))


def run_suite(args):
    if args.episodes < 1 or args.seed < 0 or not 1 <= args.workers <= 3:
        raise ValueError("回合数需为正，种子非负，评估进程上限3")
    index=json.loads(args.model_index.read_text())
    methods=[]
    specs=[]
    for entry in index["models"]:
        path=(args.model_index.parent/entry["model"]).resolve()
        methods.append({"id": entry["run"], "name": entry["name"], "model": str(path),
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        specs.append(inference_protocol(path))
    methods.append({"id":"random", "name":"随机搜索", "model":None})
    if len(methods)!=5:
        raise ValueError("此次评估需要四个归档模型和随机搜索")
    if not 1 <= args.budget <= min(s["episode_steps"] for s in specs):
        raise ValueError("评估预算超过模型支持范围")
    if len({s["digital_levels"] for s in specs})!=1 or any(s["diagnostics"]!=specs[0]["diagnostics"] for s in specs):
        raise ValueError("配对评估需使用相同数字控制级数和PD候选判据")
    stamp=datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S")
    output=(args.output or ROOT/"runs"/f"evaluation-five-domains-{stamp}").resolve()
    output.mkdir(parents=True,exist_ok=False)
    (output/"tasks").mkdir()
    base=read_simulation(args.simulation_config)
    if any(spec["sensor"]!=specs[0]["sensor"] for spec in specs) or sensor_spec(base)!=specs[0]["sensor"]:
        raise ValueError("模型与评估环境的 PD 或采样网格不同")
    base.setdefault("model_feedback",{})["enabled"]=False
    # 本入口直接调用物理桥接，每个动作只有一次完整2000圈请求，没有提前判废路径。
    base["reinforcement_learning"]["early_rejection"]={"enabled":False}
    pool=json.loads(args.task_manifest.read_text())
    physical_tasks=[task for task in pool["tasks"] if task["split"]=="test"]
    if not physical_tasks:
        raise ValueError("物理任务池中没有 test 配置")
    tasks=[]
    for domain_index,(domain,label,birefringence,epc,physical) in enumerate(DOMAINS):
        for repetition in range(args.episodes):
            config=json.loads(json.dumps(base))
            factors={}
            pool_id=None
            if physical:
                selected=physical_tasks[repetition % len(physical_tasks)]
                factors=selected["factors"]
                pool_id=selected["id"]
                for element in config["elements"]:
                    for key in element["parameters"]:
                        factor=factors.get(f"{element['name']}.{key}")
                        if factor is not None:
                            element["parameters"][key]*=factor
            config_path=cached_config(config,ROOT/"artifacts/task_cache")
            task_id=f"{domain}_{args.seed+repetition}"
            folder=output/"tasks"/task_id
            folder.mkdir()
            # 轮换方法顺序，各模型不会总在同一位置运行。
            shift=(domain_index+repetition)%len(methods)
            ordered=methods[shift:]+methods[:shift]
            task={"id":task_id,"domain":domain,"label":label,"seed":args.seed+repetition,
                  "config":str(config_path),"output":str(folder),"budget":args.budget,"warmup_rounds":specs[0]["warmup_rounds"],
                  "birefringence_randomized":birefringence,"epc_randomized":epc,"physical_task":pool_id,
                  "physical_factors":factors,"methods":ordered,"diagnostics":specs[0]["diagnostics"],
                  "digital_levels":specs[0]["digital_levels"]}
            save_json(folder/"task.json",task)
            tasks.append(task)
    manifest={"suite":"five_domains","methods":methods,"tasks":tasks,"budget":args.budget,
              "episodes_per_domain_method":args.episodes,"max_workers":args.workers,"early_rejection":False,
              "rounds_per_action":2000,"stop_on_candidate":False,"extra_hold_rounds":0,
              "simulation_config":str(args.simulation_config.resolve()),"physical_task_manifest":str(args.task_manifest.resolve()),
              "deterministic":args.deterministic,"device":args.device,"created_at":stamp}
    save_json(output/"manifest.json",manifest)
    (output/"README.md").write_text(
        f"# 五类环境评估进行中\n\n四个冻结模型与随机搜索，各环境{args.episodes}回合，每回合{args.budget}动作。"
        f"每个动作完整演化2000圈，提前返回关闭，最多{args.workers}个评估进程。\n\n"
        "进度见 [status.json](status.json)，已完成回合的统计见 [summary.json](summary.json)。"
        "各回合参数、映射、矩阵与波形保存在 tasks 文件夹。完成后自动生成图表与 report.html。\n")
    save_json(output/"status.json",{"stage":"running","expected_episodes":len(tasks)*len(methods),"completed_episodes":0,"max_workers":args.workers})
    print(f"[Suite] output={output} episodes={len(tasks)*len(methods)} workers={args.workers}",flush=True)
    os.environ.update(OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
    started=time.perf_counter()
    failures=[]
    last_plot_count=0
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context("spawn"),
                             initializer=initialize_worker,initargs=(methods,args.deterministic,args.device)) as executor:
        pending={executor.submit(evaluate_task,task):task for task in tasks}
        while pending:
            done,_=wait(pending,timeout=10,return_when=FIRST_COMPLETED)
            for future in done:
                task=pending.pop(future)
                try:
                    future.result()
                except Exception as error:
                    failures.append({"task":task["id"],"error":repr(error)})
                    (output/"STOP").touch()
            summary=analyze_suite(output,plots=False)
            if summary["completed_episodes"]>=last_plot_count+5:
                analyze_suite(output,plots=True)
                last_plot_count=summary["completed_episodes"]
            active=[]
            for path in (output/"tasks").glob("*/status.json"):
                state=json.loads(path.read_text())
                active.append({"task":path.parent.name,**state})
            save_json(output/"status.json",{"stage":"running" if not failures else "stopping_after_error",
                      "completed_episodes":summary["completed_episodes"],"expected_episodes":summary["expected_episodes"],
                      "seconds":time.perf_counter()-started,"pending_tasks":len(pending),"failures":failures,"max_workers":args.workers,
                      "completed_actions":sum(item.get("completed_actions",0) for item in active),"tasks":active})
    summary=analyze_suite(output,plots=True)
    stage="failed" if failures else "completed" if summary["completed_episodes"]==summary["expected_episodes"] else "cancelled"
    save_json(output/"status.json",{"stage":stage,"completed_episodes":summary["completed_episodes"],
              "expected_episodes":summary["expected_episodes"],"seconds":time.perf_counter()-started,"failures":failures,"max_workers":args.workers})
    print(f"[Suite] {stage}: {output/'report.html'}",flush=True)
    if failures:
        raise RuntimeError(failures)
