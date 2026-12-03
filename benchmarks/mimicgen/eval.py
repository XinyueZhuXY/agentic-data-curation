#!/usr/bin/env python3
"""Evaluate a policy checkpoint on MimicGen.

    eval.py --task TASK --arch bcrnn|bctransformer|act|dp --ckpt PATH --split dev|heldout --n 200 [--start 0]
            [--record K] [--workers W] [--n-action-steps K] [--device cpu|cuda] --out RESULT.json

Scenes: heldout 2,000,000-2,000,199, dev 1,000,000+ (benchmarks/robosuite_common/evaluate.py).
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from benchmarks.mimicgen.env import BENCH, HORIZONS, NEEDS_MIMICGEN  # noqa: E402
from benchmarks.robosuite_common.evaluate import main  # noqa: E402

if __name__ == "__main__":
    main(BENCH, str(HERE), HORIZONS, NEEDS_MIMICGEN)
