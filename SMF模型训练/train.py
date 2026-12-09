#!/usr/bin/env python3
"""进入本地官方源码中的SMF训练脚本。"""

import runpy
import sys
from pathlib import Path


repository = Path(__file__).resolve().parent / "neuraloperator"
sys.path.insert(0, str(repository))
runpy.run_path(str(repository / "scripts/train_smf.py"), run_name="__main__")
