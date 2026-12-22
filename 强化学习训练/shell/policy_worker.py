"""仿真反馈常驻进程，标准输出只传递逐行 JSON 消息。"""

import contextlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    controller = None
    for line in sys.stdin:
        try:
            request = json.loads(line)
            command = request["command"]
            if command == "load":
                path = request.get("model_path")
                if not path:
                    run = Path((ROOT / "artifacts/latest_run.txt").read_text().strip())
                    path = run / "diagnostics/latest_model.zip"
                with contextlib.redirect_stdout(sys.stderr):
                    from optics_training.controller import PolicyController

                    controller = PolicyController(
                        path,
                        device=request.get("device", "cpu"),
                        deterministic=request.get("deterministic", False),
                        simulation_config=request["simulation_config"],
                    )
                result = {"model_path": str(controller.model_path), "max_actions": controller.max_actions}
            elif command == "reset":
                if controller:
                    controller.reset()
                result = {}
            elif command == "infer":
                if controller is None:
                    raise RuntimeError("尚未加载模型")
                result = controller.infer(request["signal"], request["phases_deg"])
            elif command == "close":
                print(json.dumps({"ok": True}), flush=True)
                return
            else:
                raise ValueError(f"未知命令: {command}")
            print(json.dumps({"ok": True, **result}, allow_nan=False, ensure_ascii=False), flush=True)
        except Exception as error:
            print(json.dumps({"ok": False, "error": str(error)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
