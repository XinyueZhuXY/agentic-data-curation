#!/usr/bin/env python3
"""Evaluate a policy checkpoint on robomimic.

    eval.py --task square --arch bcrnn --ckpt RUN/checkpoints/last.pth --split dev|heldout --n 200 [--start 0]
            [--record K] [--workers W] --out RESULT.json

Scenes: heldout 2,000,000-2,000,199, dev 1,000,000+ (benchmarks/robosuite_common/evaluate.py).
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from benchmarks.robomimic.env import BENCH, HORIZONS, NEEDS_MIMICGEN  # noqa: E402
from benchmarks.robosuite_common.evaluate import main  # noqa: E402

if __name__ == "__main__":
    main(BENCH, str(HERE), HORIZONS, NEEDS_MIMICGEN)
