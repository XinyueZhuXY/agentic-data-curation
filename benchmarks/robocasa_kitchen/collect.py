#!/usr/bin/env python3
"""Collect demos for a RoboCasa kitchen task from privileged code.

    collect.py TASK PROGRAM_DIR N OUT.hdf5 --seed-start S [--action-noise SIGMA] [--perturb SPEC ...]
               [--perturb-share P] [--workers K] [--obs lowdim|image] [--cameras C1 C2] [--size PX] [--check]

PROGRAM_DIR/workflow/workflow.json (GaP graph) runs on scenes S, S+1, ...; only successful episodes are written
(benchmarks/robosuite_common/graph_collect.py).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmarks.robosuite_common.graph_collect import main  # noqa: E402

if __name__ == "__main__":
    main("robocasa_kitchen", __doc__)
