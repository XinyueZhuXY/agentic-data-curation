#!/usr/bin/env python3
"""Collect demos for a MimicGen task from privileged code.

    collect.py TASK PROGRAM_DIR N OUT.hdf5 --seed-start S [--action-noise SIGMA] [--perturb SPEC ...]
               [--perturb-share P] [--workers K] [--obs lowdim|image] [--cameras C1,C2] [--size PX] [--check]

PROGRAM_DIR/workflow/workflow.json (GaP graph, benchmarks/robosuite_common/graph_collect.py; vision graphs run in
the sim_adapters backend named by PROGRAM_DIR/gap_program.json) or PROGRAM_DIR/program.py (scripted program,
benchmarks/robosuite_common/scripted_collect.py) is run on scenes S, S+1, ...; only successful episodes are written.

Images are always rendered from the stored states with the official-matching renderer
(benchmarks/robosuite_common/render_images.py), never recorded live: collection runs low-dim, and --obs image renders
the cameras afterwards.
"""
import argparse
import os
import sys
from pathlib import Path

import h5py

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
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--obs", default="lowdim", choices=["lowdim", "image"],
                   help="lowdim: states + low-dim obs. image: the same, then camera images rendered from the stored "
                        "states (render_images.py)")
    p.add_argument("--cameras", default="agentview,robot0_eye_in_hand", help="image cameras (with --obs image)")
    p.add_argument("--size", type=int, default=84, help="image size (with --obs image)")
    p.add_argument("--check", action="store_true", help="program check: N attempts, report success, write nothing")
    perturb.add_args(p)
    perturb.add_check_args(p)
    a = p.parse_args()
    ck = perturb.check_kwargs(a, a.out) if a.check else {}
    for s in a.perturb:
        perturb.Spec.parse(s)
    td = Path(a.code_dir).resolve()
    image = a.obs == "image" and not a.check
    out = (a.out + ".lowdim.hdf5") if image else a.out
    if (td / "workflow" / "workflow.json").exists():
        from benchmarks.robosuite_common import graph_collect
        graph_collect.collect("benchmarks.mimicgen.env", load_task_meta(HERE, a.task), a.task, td, a.n, out,
                              a.seed_start, a.perturb, a.perturb_share, a.action_noise, a.workers, "lowdim", a.check, **ck)
    elif (td / "program.py").exists():
        scripted_collect.collect("benchmarks.mimicgen.env", load_task_meta(HERE, a.task), a.task, td, a.n, out,
                                 a.seed_start, a.perturb, a.perturb_share, a.action_noise, a.workers, "lowdim", a.check, **ck)
    else:
        sys.exit(f"{td}: no workflow/workflow.json (GaP graph) or program.py (scripted program)")
    if image:
        import subprocess
        env = dict(os.environ, MUJOCO_GL="egl")
        env.setdefault("CUDA_VISIBLE_DEVICES", "0")  # EGL needs a visible GPU even though nothing else uses it
        cmd = [sys.executable, "-m", "benchmarks.robosuite_common.render_images", "--bench", "mimicgen", "--task", a.task,
               "--src", out, "--out", a.out, "--size", str(a.size), "--cameras", *a.cameras.split(","),
               "--workers", str(a.workers)]
        subprocess.run(cmd, cwd=str(HERE.parents[1]), env=env, check=True)
        os.remove(out)
        with h5py.File(a.out, "a") as f:  # render_images copies the low-dim file; keep its collection attrs
            f["data"].attrs["images"] = f"{a.size}px {a.cameras} rendered from states (render_images.py)"


if __name__ == "__main__":
    main()
