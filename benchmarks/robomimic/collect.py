#!/usr/bin/env python3
"""Collect demos for a robomimic task from privileged code.

    collect.py TASK PROGRAM_DIR N OUT.hdf5 --seed-start S [--action-noise SIGMA] [--perturb SPEC ...]
               [--perturb-share P] [--workers K] [--obs lowdim|image] [--check]

PROGRAM_DIR/workflow/workflow.json (GaP graph, benchmarks/robosuite_common/graph_collect.py) or
PROGRAM_DIR/program.py (scripted program, benchmarks/robosuite_common/scripted_collect.py) is run on scenes
S, S+1, ...; only successful episodes are written (robomimic HDF5 layout). --check reports success only.
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from benchmarks.robosuite_common import perturb, scripted_collect  # noqa: E402
from benchmarks.robosuite_common.rsenv import load_task_meta  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("task")
    p.add_argument("code_dir")
    p.add_argument("n", type=int)
    p.add_argument("out")
    p.add_argument("--seed-start", type=int, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--obs", default="lowdim", choices=["lowdim", "image"])
    p.add_argument("--check", action="store_true", help="program check: report success, write nothing")
    perturb.add_args(p)
    perturb.add_check_args(p)
    a = p.parse_args()
    ck = perturb.check_kwargs(a, a.out) if a.check else {}
    if a.check and ck["record"] and not ck["record_out"]:
        ck["record_out"] = a.out
    td = Path(a.code_dir)
    specs = [s for s in a.perturb if perturb.Spec.parse(s)]
    if (td / "workflow" / "workflow.json").exists():
        from benchmarks.robosuite_common import graph_collect
        graph_collect.collect("benchmarks.robomimic.env", load_task_meta(HERE, a.task), a.task, td, a.n, a.out,
                              a.seed_start, specs, a.perturb_share, a.action_noise, a.workers, a.obs, a.check, **ck)
    elif (td / "program.py").exists():
        scripted_collect.collect("benchmarks.robomimic.env", load_task_meta(HERE, a.task), a.task, td, a.n, a.out,
                                 a.seed_start, specs, a.perturb_share, a.action_noise, a.workers, a.obs, a.check, **ck)
    else:
        sys.exit(f"{td}: no workflow/workflow.json (GaP graph) or program.py (scripted program)")


if __name__ == "__main__":
    main()
