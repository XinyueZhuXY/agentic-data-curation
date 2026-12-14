#!/usr/bin/env python3
"""Evaluate a policy checkpoint on RoboCasa kitchen.

    eval.py --task TASK --arch act --ckpt PATH --split dev|heldout --n 200 [--start 0]
            [--record K] [--workers W] [--n-action-steps K] [--device cpu|cuda] --out RESULT.json

Scenes: heldout the first 200 valid scenes from 2,000,000, dev the valid scenes from 1,000,000 (benchmarks/robosuite_common/evaluate.py).
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from benchmarks.robocasa_kitchen.env import BENCH, HORIZONS, IMAGE_SIZE  # noqa: E402
from benchmarks.robosuite_common.evaluate import main  # noqa: E402

if __name__ == "__main__":
    os.environ.setdefault("IMAGE_SIZE", str(IMAGE_SIZE))   # read by the policy loader
    main(BENCH, str(HERE), HORIZONS)
