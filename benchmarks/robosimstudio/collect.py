#!/usr/bin/env python
"""Collect demonstrations from a GaP program on a RoboSimStudio task.

    python -m benchmarks.robosimstudio.collect TASK PROGRAM_DIR N OUT/demo.hdf5 --seed-start S [--workers W]
        [--action-noise SIGMA] [--perturb SPEC ...] [--perturb-share P] [--check] [--seeds A,B,..]

TASK = insert_plate or tape_in_drawer (common.TASKS). PROGRAM_DIR holds `workflow/workflow.json`
(+ `workflow/scripts/`), a GaP graph in the task's profile. Run under the RoboSimStudio interpreter (setup/robosimstudio.sh) from the repository root. Each episode is
the sim_adapters RoboSimStudio episode (environment, randomization and the task's own success check unchanged):
reset at a seed, `gap.execute` of the graph, then up to 100 holding steps until the goal latches (record.py). Scenes
are seeds S, S+1, ... (each used once); W episode processes run in parallel. Physics runs on the CPU; cameras render
with OpenGL (EGL) on the first GPU of CUDA_VISIBLE_DEVICES (MUJOCO_EGL_DEVICE_ID).

Collect: runs rounds of fresh seeds until N episodes succeeded (at most 3N + 50 attempts), keeps the first N
successes in seed order and writes them to OUT (robomimic layout, build_demos.py): per demo at 20 Hz,
obs/zed_left_rgb, obs/left_wrist_rgb, obs/right_wrist_rgb (RGB at the task's policy image size, gzip, with the policy
sensor model applied),
obs/state (14), actions (14: [qL(6), openL, qR(6), openR], the command of the next control step), states (21: the task's
three object world poses; analysis only), step_index + attr step_names (the GaP node running),
executed_actions, perturbed, attrs seed, perturbations (JSON), action_noise. Prints `attempts A kept K`.

Check (--check): runs exactly N seeds (S.. or --seeds A,B,.. in that order) without camera images and prints
`K/N succeeded`; OUT holds per episode (data/ep_<seed>) actions, state, states, step_index and attrs seed, success.

Noise and pushes (record.py; the semantics of benchmarks/robosuite_common/perturb.py):
  --action-noise SIGMA    execute clean + N(0, SIGMA^2) rad on the 12 arm joint targets of every 20 Hz step.
  --perturb STEP:hand|hand_left|hand_right:MM[:DIR[:STEPS]]   push that hand's tool centre MM mm when the graph
                          first enters node STEP.
  --perturb STEP:object:MM[:DIR]   move the task's first object (or PROGRAM_DIR/gap_program.json "step_objects"[STEP]) MM mm once.
  --perturb-share P       share of episodes perturbed (default 1; drawn per scene from the seed).
Both modes print `perturbed episodes completed P/Q` (Q = episodes in which a push or object move acted, P = those
that succeeded).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmarks.robosimstudio import build_demos  # noqa: E402
from benchmarks.robosimstudio import common as C  # noqa: E402
from benchmarks.robosuite_common import perturb as P  # noqa: E402

TASKS = C.TASKS


def child_env() -> dict:
    """The environment of the episode processes: repository on PYTHONPATH, CPU physics, EGL on the job's GPU."""
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{REPO}:{env.get('PYTHONPATH', '')}"
    gpu = (env.get("CUDA_VISIBLE_DEVICES") or "0").split(",")[0]
    env.setdefault("MUJOCO_EGL_DEVICE_ID", gpu)
    env.update(MUJOCO_GL="egl", CUDA_VISIBLE_DEVICES="", JAX_PLATFORMS="cpu", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    return env


def run_round(task: Path, program: Path, seeds: list[int], work: Path, workers: int, images: bool, k: int,
              recovery: list[str] | None = None) -> None:
    env = child_env()
    procs = []
    workers = max(1, min(workers, len(seeds)))
    for w in range(workers):
        part = seeds[w::workers]
        cmd = [sys.executable, "-m", "benchmarks.robosimstudio.record", "--task", str(task),
               "--graph", str(program / "workflow"), "--seeds", ",".join(map(str, part)), "--out", str(work / f"w{w}")]
        cmd += ["--zlib"] if images else ["--no-images"]
        cmd += recovery or []
        log = open(work / f"round{k}_w{w}.log", "w")
        procs.append(subprocess.Popen(cmd, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT))
    for p in procs:
        p.wait()


def results(work: Path) -> dict[int, dict]:
    rows = {}
    for f in sorted(work.glob("w*/episode_results.jsonl")):
        for line in f.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                rows[int(r["seed"])] = r
    return rows


def acted(row: dict) -> bool:
    """A hand push ran or an object was moved in this episode."""
    return any(e.get("kind", "").startswith("hand") or e.get("object") for e in row.get("perturbations") or [])


def perturbed_counts(rows: dict, seeds) -> tuple[int, int, int]:
    rs = [rows.get(s, {}) for s in seeds]
    q = [r for r in rs if acted(r)]
    return (sum(bool(r.get("success")) for r in q), len(q),
            sum(1 for r in rs if r.get("perturb_active") and not acted(r)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task", choices=sorted(TASKS))
    ap.add_argument("program")
    ap.add_argument("n", type=int)
    ap.add_argument("out")
    ap.add_argument("--seed-start", type=int, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--action-noise", type=float, default=0.0)
    ap.add_argument("--perturb", action="append", default=[])
    ap.add_argument("--perturb-share", type=float, default=1.0)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--seeds", default="", help="check these seeds instead of a block")
    ap.add_argument("--keep-npz", action="store_true")
    a = ap.parse_args()
    if not 0.0 <= a.action_noise <= 0.2 or not 0.0 < a.perturb_share <= 1.0:
        sys.exit("--action-noise must be in [0, 0.2] rad, --perturb-share in (0, 1]")
    try:
        [P.Spec.parse(x) for x in a.perturb]
    except ValueError as e:
        sys.exit(str(e))
    C.select(a.task)
    task = C.TASK_FILE
    program = Path(a.program).resolve()
    if not (program / "workflow" / "workflow.json").is_file():
        sys.exit(f"{program}/workflow/workflow.json not found")
    gt = json.loads((program / "gap_program.json").read_text()) if (program / "gap_program.json").is_file() else {}
    recovery = []
    if a.action_noise > 0 or a.perturb:
        recovery = (["--action-noise", str(a.action_noise), "--perturb-share", str(a.perturb_share),
                     "--step-objects", json.dumps(gt.get("step_objects") or {})] + [f"--perturb={x}" for x in a.perturb])
    out = Path(a.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    work = out.parent / ("_check" if a.check else "_rec")
    work.mkdir(exist_ok=True)

    if a.check:
        seeds = [int(s) for s in a.seeds.split(",") if s.strip()] or list(range(a.seed_start, a.seed_start + a.n))
        C.check_seeds(seeds)
        run_round(task, program, seeds, work, a.workers, images=False, k=0, recovery=recovery)
        rows = results(work)
        ok = [s for s in seeds if rows.get(s, {}).get("success")]
        with h5py.File(out, "w") as h:
            data = h.create_group("data")
            for s in seeds:
                g = data.create_group(f"ep_{s}")
                r = rows.get(s, {})
                g.attrs.update(seed=s, success=bool(r.get("success")), termination=str(r.get("termination_reason")),
                               graph_error=str(r.get("graph_error")), episode_length=int(r.get("episode_length") or 0),
                               perturbations=json.dumps(r.get("perturbations") or []), action_noise=a.action_noise)
                f = next(work.glob(f"w*/episodes/seed_{s}.npz"), None)
                if f is not None:
                    z = np.load(f)
                    g.create_dataset("actions", data=z["actions"])
                    g.create_dataset("executed_actions", data=z["executed_actions"])
                    g.create_dataset("perturbed", data=z["perturbed_actions"])
                    g.create_dataset("state", data=z["state"])
                    g.create_dataset("states", data=z["objects"])
                    ns = build_demos.node_steps(f.parent.parent, s, z["step"])
                    if ns is not None:
                        g.create_dataset("step_index", data=ns[0])
                        g.attrs["step_names"] = json.dumps(ns[1])
        fails = {s: f"{rows.get(s, {}).get('termination_reason')}: {rows.get(s, {}).get('graph_error')}"
                 for s in seeds if s not in ok}
        (out.parent / "check_failures.json").write_text(json.dumps(fails, indent=1))
        for s in ok:    # GaP traces (camera images at every observation call) are kept for failed episodes only
            for t in work.glob(f"w*/traces/{s}"):
                shutil.rmtree(t, ignore_errors=True)
        lens = [rows[s]["episode_length"] for s in ok]
        print(json.dumps({"n": len(seeds), "successes": len(ok),
                          "steps_p50": float(np.median(lens)) if lens else None}))
        print(P.episodes_line(*perturbed_counts(rows, seeds)))
        print(f"{len(ok)}/{len(seeds)} succeeded")
        return

    next_seed, k = a.seed_start, 0
    limit = 3 * a.n + 50
    while True:
        rows = results(work)
        kept = sum(1 for r in rows.values() if r.get("success"))
        attempts = len(rows)
        if kept >= a.n or attempts >= limit:
            break
        rate = max(0.3, (kept + 1) / (attempts + 1))
        size = min(limit - attempts, max(a.workers, math.ceil((a.n - kept) / rate * 1.05)))
        seeds = list(range(next_seed, next_seed + size))
        C.check_seeds(seeds)
        next_seed += size
        print(f"round {k}: seeds {seeds[0]}-{seeds[-1]} (kept {kept}/{a.n}, attempts {attempts})", flush=True)
        run_round(task, program, seeds, work, a.workers, images=True, k=k, recovery=recovery)
        k += 1
    rows = results(work)
    summary = build_demos.build(",".join(str(p) for p in sorted(work.glob("w*")) if p.is_dir()), str(out), n=a.n,
                                compression="gzip", source=f"program {program.name}, seeds from {a.seed_start}",
                                delete_sources=not a.keep_npz,
                                recovery={"action_noise": a.action_noise, "perturb": a.perturb,
                                          "perturb_share": a.perturb_share} if recovery else None)
    used = sorted(s for s, r in rows.items() if r.get("success"))[:a.n]
    charged = [s for s in rows if not used or s <= used[-1]]   # charged attempts: up to the last kept seed
    (out.parent / "demo_stats.json").write_text(json.dumps(
        {"attempts": len(charged), "successes": summary["kept"], "num_demos": summary["kept"],
         "num_frames": summary["frames"], "program": str(program), "seed_start": a.seed_start}, indent=1))
    print(P.episodes_line(*perturbed_counts(rows, charged)))
    print(f"attempts {len(charged)} kept {summary['kept']}")
    if not a.keep_npz:
        for d in work.glob("w*/episodes"):
            shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    main()
