"""使用冻结策略控制仿真窗口中的 EPC。"""

import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from optics_training.tasks import read_simulation, cached_config
from optics_training.protocol import inference_protocol, sensor_spec


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, help="检查点zip；省略时使用latest_run的latest_model.zip")
    p.add_argument(
        "--simulation-config",
        type=Path,
        default=ROOT.parent / "锁模激光学习/仿真/AutomaticModeLocked/config/config.json",
    )
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--deterministic", action="store_true", help="使用均值动作；默认保留SAC随机策略")
    p.add_argument("--config-only", action="store_true")
    args = p.parse_args()
    config = read_simulation(args.simulation_config)
    if not args.model:
        run = Path((ROOT / "artifacts/latest_run.txt").read_text().strip())
        args.model = run / "diagnostics/latest_model.zip"
    if inference_protocol(args.model)["sensor"] != sensor_spec(config):
        p.error("仿真使用的 PD 后端、标度或采样窗口与所选模型不一致")
    config["model_feedback"] = {
        "enabled": True,
        "model_path": str(args.model.resolve()) if args.model else "",
        "device": args.device,
        "deterministic": args.deterministic,
    }
    path = cached_config(config, ROOT / "artifacts/task_cache")
    print(f"[PolicyView] config={path}", flush=True)
    if not args.config_only:
        executable = ROOT.parent / "build/workspace/AutomaticModeLocked/AutomaticModeLocked"
        raise SystemExit(subprocess.call([str(executable), "--config", str(path)], cwd=ROOT.parent))


if __name__ == "__main__":
    main()
