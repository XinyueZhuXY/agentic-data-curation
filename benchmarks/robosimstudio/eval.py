#!/usr/bin/env python
"""Evaluate an ACT checkpoint (policies/act) on a RoboSimStudio task over seeded scenes.

    python -m benchmarks.robosimstudio.eval --task TASK --arch act --ckpt RUN_DIR|checkpoint.pt
        --split heldout|dev --n 200 [--start 0] [--n-action-steps K] [--workers 8] [--scenes FILE] [--record R]
        --out RESULT.json
    python -m benchmarks.robosimstudio.eval --task TASK --split heldout --export-scenes FILE

TASK = insert_plate or tape_in_drawer (common.TASKS). Scenes: heldout = the task's 200 held-out evaluation
scenes (evaluation/heldout_scenes/<setting>.npz; seeds from 249,000,000 and 245,000,000); dev = the task's
development seeds + start + i. Run under the RoboSimStudio interpreter from
the repository root with one GPU in CUDA_VISIBLE_DEVICES: W simulator processes (rollout.py; physics on the CPU,
cameras through EGL on that GPU) each start one policy server (benchmarks/vabar/policy_server.py under LEROBOT_PYTHON)
on the GPU. Every 20 Hz control step the policy gets the three cameras (at the task's policy image size) and the 14-D joint state through the
task's policy sensor model, and its action is applied; an episode ends when the task's goal latches (success) or
after --horizon control steps (default: 3,000). --n-action-steps K: actions executed per predicted chunk (default 20).
--scenes FILE: compare each scene's reset with the stored one (scene_match per episode, scene_mismatches in the
result). --export-scenes FILE: write that file for the split's scenes (no policy needed).

Writes RESULT.json ({n, successes, success, split, episodes: [{seed, success, steps, termination}]}) and, beside it,
RESULT_runs/ (per worker rows and logs). A dev evaluation also keeps the low-dimensional record of every episode in
RESULT_runs/rollouts/shard_0.hdf5 (group ep_<seed>: obs/state, actions, states, attrs seed, success); --record R
also keeps the camera frames of the first R dev episodes in RESULT_runs/rollouts/frames_0.hdf5.
"""

from __future__ import annotations

import argparse
import json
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

from benchmarks.robosimstudio import common as C  # noqa: E402

TASKS = C.TASKS


def seeds_for(split: str, start: int, n: int) -> list[int]:
    if split == "heldout":
        if start < 0 or start + n > C.HELDOUT_N:
            sys.exit(f"the held-out split has {C.HELDOUT_N} scenes")
        return [C.HELDOUT0 + start + i for i in range(n)]
    if split != "dev":
        sys.exit(f"unknown split {split}")
    if start < 0 or start + n > C.DEV_MAX:
        sys.exit(f"dev scenes are start 0..{C.DEV_MAX - 1}")
    return [C.DEV0 + start + i for i in range(n)]


def worker_env() -> tuple[dict, str]:
    env = dict(os.environ)
    gpu = (env.get("CUDA_VISIBLE_DEVICES") or "0").split(",")[0]
    env.setdefault("MUJOCO_EGL_DEVICE_ID", gpu)
    env.update(POLICY_GPU=gpu, CUDA_VISIBLE_DEVICES="", MUJOCO_GL="egl", JAX_PLATFORMS="cpu", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1",
               PYTHONPATH=f"{REPO}:{env.get('PYTHONPATH', '')}")
    return env, gpu


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", default="insert_plate", choices=sorted(TASKS))
    ap.add_argument("--arch", default="act", choices=["act"])
    ap.add_argument("--ckpt")
    ap.add_argument("--split",  # heldout = the held-out evaluation scenes
                   default="dev", choices=["dev", "heldout"])
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--record", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out")
    ap.add_argument("--n-action-steps", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--horizon", type=int, default=None)
    ap.add_argument("--scenes", default=None, help="held-out scene file (seeds and stored initial scenes)")
    ap.add_argument("--export-scenes", default=None)
    a = ap.parse_args()
    C.select(a.task)
    a.horizon = a.horizon or C.EVAL_HORIZON
    if a.n_action_steps is not None and not 1 <= a.n_action_steps <= 40:
        sys.exit("--n-action-steps must be 1..40 (chunk 40)")
    if a.scenes:
        from benchmarks import scenes as S
        z = S.load(a.scenes)
        idx = S.select(z, a.start, a.n)
        seeds = [int(z["seeds"][i]) for i in idx]
    else:
        seeds = seeds_for(a.split, a.start, a.n or (C.HELDOUT_N if a.split == "heldout" else 50))
    env, gpu = worker_env()
    if a.export_scenes:
        sys.exit(subprocess.call([sys.executable, "-m", "benchmarks.robosimstudio.rollout", "--task", a.task,
                                  "--seeds", ",".join(map(str, seeds)), "--export-scenes",
                                  str(Path(a.export_scenes).resolve())], cwd=REPO, env=env))
    if not a.ckpt or not a.out:
        sys.exit("--ckpt and --out are required")
    out = Path(a.out).resolve()
    d = out.parent / (out.stem + "_runs")
    d.mkdir(parents=True, exist_ok=True)
    record = set(seeds[:max(0, a.record)]) if a.split == "dev" else set()
    if a.n_action_steps is not None:
        env["ACT_N_ACTION_STEPS"] = str(a.n_action_steps)
    workers = max(1, min(a.workers, len(seeds)))
    procs = []
    for w in range(workers):
        part = seeds[w::workers]
        cmd = [sys.executable, "-m", "benchmarks.robosimstudio.rollout", "--task", a.task,
               "--ckpt", str(Path(a.ckpt).resolve()), "--seeds", ",".join(map(str, part)), "--out", str(d / f"w{w}"),
               "--worker", str(w), "--horizon", str(a.horizon), "--rows", str(d / f"rows_{w}.jsonl"),
               "--record-seeds", ",".join(str(s) for s in part if s in record)]
        if a.split == "dev":
            cmd.append("--lowdim")
        if a.scenes:
            cmd += ["--scenes", str(Path(a.scenes).resolve())]
        log = open(d / f"worker_{w}.log", "a")
        procs.append(subprocess.Popen(cmd, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT))
    rcs = [p.wait() for p in procs]
    rows = {}
    for f in d.glob("w*/episode_results.jsonl"):
        for line in f.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                rows[int(r["seed"])] = r

    def ok(r):   # a success counts only if it latched within --horizon steps
        return bool(r.get("success")) and int(r.get("episode_length") or 0) <= a.horizon

    eps = [{"seed": s, "success": ok(rows.get(s, {})), "steps": rows.get(s, {}).get("episode_length"),
            "termination": rows.get(s, {}).get("termination_reason", "missing"),
            "scene_match": rows.get(s, {}).get("scene_match"), "error": rows.get(s, {}).get("error")} for s in seeds]
    k = sum(e["success"] for e in eps)
    missing = [e["seed"] for e in eps if e["termination"] in ("missing", "runner_error")]
    result = {"n": len(seeds), "successes": k, "success": k / len(seeds), "split": a.split, "start": a.start,
              "ckpt": str(a.ckpt), "n_action_steps": a.n_action_steps or 20, "horizon": a.horizon,
              "sensor_model": C.SENSORS_SHA256 if C.sensors_on() else "off", "errors_or_missing": missing,
              "worker_exit_codes": rcs, "episodes": eps}
    if a.scenes:
        result["scenes"] = str(a.scenes)
        result["scene_mismatches"] = [e["seed"] for e in eps if e["scene_match"] is False]
    recs = {int(f.stem.split("_")[1]): f for f in d.glob("w*/records/seed_*.npz")}

    def episode(hh, s, z, images):
        g = hh.create_group(f"ep_{s}")
        o = g.create_group("obs")
        if images:
            for key in C.IMAGE_KEYS:
                o.create_dataset(key, data=z[key], chunks=(1, *z[key].shape[1:]), compression="gzip", compression_opts=1)
        o.create_dataset("state", data=z["state"])
        g.create_dataset("actions", data=z["actions"])
        g.create_dataset("states", data=z["objects"])
        g.attrs.update(seed=s, success=ok(rows.get(s, {})), steps=len(z["actions"]),
                       termination=str(rows.get(s, {}).get("termination_reason", "missing")))

    if recs:
        (d / "rollouts").mkdir(exist_ok=True)
        tmp = d / "rollouts" / ".shard_0.hdf5.tmp"
        with h5py.File(tmp, "w") as h:
            for s in sorted(recs):
                with np.load(recs[s]) as z:
                    episode(h, s, z, False)
        os.replace(tmp, d / "rollouts" / "shard_0.hdf5")
    out.write_text(json.dumps(result, indent=1))
    framed = [s for s in sorted(recs) if s in record]
    if framed:
        tmp = d / "rollouts" / ".frames_0.hdf5.tmp"
        with h5py.File(tmp, "w") as hf:
            for s in framed:
                with np.load(recs[s]) as z:
                    if all(k2 in z for k2 in C.IMAGE_KEYS):
                        episode(hf, s, z, True)
        os.replace(tmp, d / "rollouts" / "frames_0.hdf5")
    for f in d.glob("w*/records"):
        shutil.rmtree(f, ignore_errors=True)
    print(json.dumps({k2: result[k2] for k2 in ("n", "successes", "success", "split", "errors_or_missing")}))
    if missing and len(missing) > len(seeds) // 10:
        sys.exit(f"{len(missing)} episodes errored or missing")


if __name__ == "__main__":
    main()
