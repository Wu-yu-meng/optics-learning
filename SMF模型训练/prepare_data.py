#!/usr/bin/env python3
"""在教师已有的部署环境中生成数据，不向训练环境安装TensorRT/OpenVINO。"""

import argparse
import subprocess
from pathlib import Path

from smf_distill.config import ROOT, local_path, read_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/default.json")
    parser.add_argument("--overwrite", action="store_true")
    arguments = parser.parse_args()
    config = read_config(arguments.config)
    command = [str(local_path(config["teacher"]["python"])), str(ROOT / "generate_data.py"),
               "--config", str(arguments.config.resolve())]
    if arguments.overwrite:
        command.append("--overwrite")
    subprocess.run(command, check=True, cwd=ROOT)


if __name__ == "__main__":
    main()
