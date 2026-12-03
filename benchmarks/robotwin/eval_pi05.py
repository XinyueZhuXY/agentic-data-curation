#!/usr/bin/env python3
"""Multi-task evaluation of a pi0.5 RoboTwin checkpoint (one policy server, eval.py --arch pi05 per task).

  python -m benchmarks.robotwin.eval --task multitask --arch pi05 --ckpt CKPT_STEP_DIR --split dev|heldout --n N
      [--start S] [--record K] [--workers W] [--n-action-steps A] [--tasks t1+t2] --out OUT/eval.json

Starts policies/openpi/serve.py (RoboTwin's create_trained_policy, config pi05_aloha_full_base, the checkpoint's own
norm stats) on the first visible GPU under $OPENPI_PYTHON (default $OPENPI_ROOT/.venv/bin/python; JAX takes
$OPENPI_MEM_FRACTION of the GPU memory, default 0.45 of a 48 GB GPU, the rest is for rendering), then runs
benchmarks/robotwin/eval.py --arch pi05 once per task (deploy_policy.eval semantics; A actions executed per predicted
chunk, default pi0_step 50 = RoboTwin's deploy_policy.yml), demo_clean, rendering on the same GPU.
Tasks: --tasks, else $RT_TASKS, else multitask.DEFAULT_TASKS (the five-task setting).
heldout = splits/<task>_heldout50.json, 50 scenes per task (5 tasks: n = 250).
dev  = splits/<task>_dev50.json (50 per task from 9,100,000; disjoint from heldout):
       episode i of [start, start+n) -> task i % len(tasks), scene i // len(tasks).
OUT/eval.json: per_episode = eval.py's records + 'task', 'task_id', 'scene_seed' and 'seed' = (task id + 1) *
100,000,000 + scene seed (unique over tasks; task ids are positions in multitask.TASKS); per-task outputs in
OUT/<task>/ (eval.json, eval_steps/, eval_videos/); OUT/rollouts/<task>_shard<k>.hdf5 = links data/demo_<id> -> the
per-step recordings of EVERY dev episode (actions, joints, sim states; head-camera frames only for the first --record K);
the held-out split records nothing (eval.py writes no eval_steps/ on heldout50).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
from multitask import DEFAULT_TASKS, TASKS  # noqa: E402

ROBOTWIN_ROOT = Path(os.path.expanduser(os.environ.get("ROBOTWIN_ROOT", "RoboTwin"))).resolve()
OPENPI_ROOT = Path(os.path.expanduser(os.environ.get("OPENPI_ROOT", str(ROBOTWIN_ROOT / "policy" / "pi05")))).resolve()
OPENPI_PYTHON = os.environ.get("OPENPI_PYTHON", str(OPENPI_ROOT / ".venv" / "bin" / "python"))
CLIENT_PY = os.environ.get("ROBOTWIN_PYTHON", sys.executable)   # RoboTwin env with openpi_client installed
CONFIG = "pi05_aloha_full_base"   # full fine-tune (all weights trained)


LINK_ROLLOUTS = r"""
import glob, os, sys, h5py
steps, dst, t, tid = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
for f in sorted(glob.glob(os.path.join(steps, "shard*.hdf5"))):
    o = os.path.join(dst, f"{t}_{os.path.basename(f)}")
    with h5py.File(f, "r") as fi, h5py.File(o + ".part", "w") as fo:
        for k in (fi.get("data") or {}):
            fo[f"data/demo_{(tid + 1) * 100_000_000 + int(k.split('_')[1])}"] = h5py.ExternalLink(f, f"data/{k}")
    os.replace(o + ".part", o)
"""


def uid(task_id: int, seed: int) -> int:
    """Episode id unique over the ten tasks (the scene seeds of different tasks overlap): (task id + 1) * 1e8 + seed."""
    return (task_id + 1) * 100_000_000 + seed


def free_port() -> int:
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", default="multitask"); p.add_argument("--arch", default="pi05")
    p.add_argument("--ckpt", required=True); p.add_argument("--split", default="dev", choices=["dev", "heldout"])
    p.add_argument("--n", type=int, default=100); p.add_argument("--start", type=int, default=0)
    p.add_argument("--record", type=int, default=0); p.add_argument("--workers", type=int, default=2)
    p.add_argument("--n-action-steps", type=int, default=0); p.add_argument("--out", required=True)
    p.add_argument("--tasks", default="", help="t1+t2 (default $RT_TASKS or the five-task setting)")
    p.add_argument("--condition", default=""); p.add_argument("--data", default="")
    a = p.parse_args()
    # SIGTERM must still stop the policy server, which runs in its own session
    import signal
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    heldout = a.split == "heldout"
    tasks = [t for t in (a.tasks or os.environ.get("RT_TASKS", "")).replace(",", "+").split("+") if t] or DEFAULT_TASKS
    if any(t not in TASKS for t in tasks):
        sys.exit(f"--tasks must be among {TASKS}")
    tasks = [t for t in TASKS if t in tasks]         # the canonical order
    if heldout and (a.n != 50 * len(tasks) or a.start):
        sys.exit(f"heldout = {50 * len(tasks)} episodes ({len(tasks)} tasks x 50 heldout50 scenes; n {50 * len(tasks)}, start 0)")
    if not heldout and a.start + a.n > 50 * len(tasks):
        sys.exit(f"dev has 50 scenes per task: start + n <= {50 * len(tasks)}")
    if a.n_action_steps and not 1 <= a.n_action_steps <= 50:
        sys.exit("--n-action-steps must be 1..50")
    ckpt = Path(a.ckpt).resolve()
    if not (ckpt / "params").is_dir():
        sys.exit(f"{ckpt} is not an openpi checkpoint step dir (no params/)")
    g = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0] or "0"
    out = Path(a.out).resolve(); od = out.parent; od.mkdir(parents=True, exist_ok=True)
    port = free_port()
    log = open(od / "server.log", "w")
    srv = subprocess.Popen([OPENPI_PYTHON, str(REPO / "policies" / "openpi" / "serve.py"), "--config", CONFIG,
                            "--ckpt-dir", str(ckpt), "--port", str(port)], cwd=str(OPENPI_ROOT), stdout=log,
                           stderr=subprocess.STDOUT, start_new_session=True,
                           env=dict(os.environ, CUDA_VISIBLE_DEVICES=g, XLA_PYTHON_CLIENT_MEM_FRACTION=os.environ.get("OPENPI_MEM_FRACTION", "0.45")))
    per_episode, per_task = [], {}
    try:
        t0 = time.time()
        while True:
            if srv.poll() is not None:
                sys.exit(f"policy server exited ({srv.returncode}); see {od}/server.log")
            if "server listening" in (od / "server.log").read_text(errors="ignore"):
                break
            if time.time() - t0 > 900:
                sys.exit("policy server did not come up in 15 min")
            time.sleep(5)
        for ti, t in enumerate(tasks):
            if heldout:
                n_t, start_t, rec_t = 50, 0, a.record // len(tasks) + (ti < a.record % len(tasks))
            else:
                idx = [i for i in range(a.start, a.start + a.n) if i % len(tasks) == ti]
                if not idx:
                    continue
                n_t, start_t = len(idx), idx[0] // len(tasks)
                rec_t = sum(1 for i in idx if i - a.start < a.record)
            sd = od / t; sd.mkdir(exist_ok=True)
            cmd = [CLIENT_PY, "-m", "benchmarks.robotwin.eval", "--task", t, "--arch", "pi05",
                   "--ckpt", f"127.0.0.1:{port}", "--ckpt-label", str(ckpt), "--condition", a.condition,
                   "--split", "heldout50" if heldout else "dev50", "--n", str(n_t), "--start", str(start_t),
                   "--workers", str(a.workers), "--gpus", g, "--record", str(rec_t), "--out", str(sd / "eval.json")]
            cmd += ["--n-action-steps", str(a.n_action_steps)] if a.n_action_steps else []
            with open(sd / "eval.log", "w") as lf:
                rc = subprocess.call(cmd, cwd=str(REPO), stdout=lf, stderr=subprocess.STDOUT,
                                     env=dict(os.environ, CUDA_VISIBLE_DEVICES=g,
                                              PYTHONPATH=os.pathsep.join([str(REPO), os.environ.get("PYTHONPATH", "")])))
            if rc:
                sys.exit(f"{t}: eval.py failed (rc {rc}); see {sd}/eval.log")
            r = json.loads((sd / "eval.json").read_text())
            per_task[t] = {"n": r["n"], "successes": r["successes"], "success": r["success"], "errors": r.get("errors", 0)}
            tid = TASKS.index(t)
            for e in r["per_episode"]:
                per_episode.append(dict(e, seed=uid(tid, int(e["seed"])), scene_seed=int(e["seed"]), task=t, task_id=tid))
            steps = sd / "eval_steps"
            if steps.is_dir():
                (od / "rollouts").mkdir(exist_ok=True)
                # data/demo_<uid> -> the task's own recording data/demo_<scene seed> (HDF5 external links)
                subprocess.run([CLIENT_PY, "-c", LINK_ROLLOUTS, str(steps), str(od / "rollouts"), t, str(tid)], check=True)
            print(f"{t}: {r['successes']}/{r['n']}", flush=True)
    finally:
        try:
            os.killpg(srv.pid, 15)
        except ProcessLookupError:
            pass
    per_episode.sort(key=lambda e: e["seed"])
    n = len(per_episode); succ = sum(bool(e["success"]) for e in per_episode)
    res = {"benchmark": "robotwin2", "task": a.task, "arch": a.arch, "ckpt": str(ckpt), "split": a.split,
           "scene_split": "heldout50" if heldout else "dev50", "n": n, "successes": succ,
           "success": round(succ / max(n, 1), 4), "per_task": per_task, "per_episode": per_episode,
           "seeds": [e["seed"] for e in per_episode], "condition": a.condition, "data": a.data,
           "n_action_steps": a.n_action_steps or 50, "config": CONFIG, "task_config": "demo_clean",
           "errors": sum(v["errors"] for v in per_task.values()),
           "tasks": tasks, "date": time.strftime("%Y-%m-%d")}
    out.write_text(json.dumps(res, indent=1))
    print(f"multitask pi05 {a.split}: {succ}/{n} = {res['success']:.3f} "
          + " ".join(f"{k}={v['successes']}/{v['n']}" for k, v in per_task.items()) + f" -> {out}")


if __name__ == "__main__":
    main()
