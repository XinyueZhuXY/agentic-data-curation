#!/usr/bin/env python
"""Evaluate an ACT checkpoint (policies/act) on VABAR tool_hanging over seeded scenes.

    python -m benchmarks.vabar.eval --task scissors_level1 --arch act --ckpt RUN_DIR|checkpoint.pt --split heldout|dev
        --n 200 [--start 0] [--n-action-steps K] [--workers 5] [--record K] --out RESULT.json

Scenes (VABAR samples from seed + episode id): heldout = 200 scenes, in this order: the frozen manifest's 25 scissors
instances (episodes 2, 6, ..., 98; the official cell's 8 are the first 8) and episodes 100,000-100,174; scene i of
the split is entry start + i. dev = episodes 3,000,000 + start + i. Run under VABAR's interpreter with one GPU in
CUDA_VISIBLE_DEVICES; the policy runs under LEROBOT_PYTHON through policy_server.py.

The rollout is policy.Policy in `python -m vabar run` (single world, lockstep clock, no env rig renders): the
policy's cameras (POLICY_CAMERAS) are rendered by its own rig every 6 control steps (10 Hz), joint targets are
interpolated over the 6 steps. At most EVAL_MAX_STEPS (default 3000) control steps; the episode ends once VABAR's goal
has held for STOP_AFTER_SUCCESS_STEPS (default 120 = 2 s) consecutive control steps with no robot body touching the
scissors (REQUIRE_RELEASE, default 1: they hang on their own). Success = that released, held success; VABAR's own
end-of-episode flag is kept per episode as vabar_success. Episodes that end with an error are run once more.
--n-action-steps K: actions executed per predicted chunk (ACT_N_ACTION_STEPS; recipe default 20 = 2 s at 10 Hz).
Records (dev split only; the held-out split keeps no records): EVERY dev episode runs with VABAR's --capture-state (a
read-only state tape; the rollout itself is unchanged) and is stored low-dimensionally for the failure analysis in
<out dir>/rollouts/shard_0.hdf5, group ep_<seed>: states [F, Q] (joint_q every 6 steps), actions [F, 14] (joint
targets, when the run wrote steps.npz), attrs seed, success (the scored one), vabar_success, steps (written to a .part
file, then renamed). --record K: the first K episodes also keep their raw VABAR episode folders (capture.npz,
contacts, events) in <out stem>_runs/; the others' raw tapes (~14 MB each) are deleted once the shard is written.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
VABAR = Path(os.environ.get("VABAR_ROOT", "."))
TABLE = list(range(2, 99, 4)) + list(range(100_000, 100_175))
DEV_BASE = 3_000_000


def scenes(split: str, start: int, n: int) -> list[int]:
    if split == "heldout":
        if start + n > len(TABLE):
            raise SystemExit(f"the held-out split has {len(TABLE)} scenes")
        return TABLE[start:start + n]
    if split == "dev":
        return [DEV_BASE + start + i for i in range(n)]
    raise SystemExit("--split heldout|dev")


def run(task, eps, args, run_dir: Path, name: str, capture: bool = False) -> list[dict]:
    env = dict(os.environ, POLICY_CKPT=str(Path(args.ckpt).resolve()),
               PYTHONPATH=f"{HERE}:{os.environ.get('PYTHONPATH', '')}")
    env.setdefault("STOP_AFTER_SUCCESS_STEPS", "120")
    env.setdefault("REQUIRE_RELEASE", "1")
    if args.n_action_steps:
        env["ACT_N_ACTION_STEPS"] = str(int(args.n_action_steps))
    cmd = [sys.executable, "-m", "vabar", "run", "--task", task, "--episodes", ",".join(map(str, eps)),
           "--solve", "policy_solution:PolicySolution", "--max-steps", os.environ.get("EVAL_MAX_STEPS", "3000"),
           "--renderer", "rtx", "--obs-render", "on-demand", "--clock", "lockstep", "--num-worlds", "1",
           "--workers", str(max(1, min(args.workers, len(eps)))), "--out", str(run_dir), "--name", name]
    if capture:
        cmd.append("--capture-state")
    print(" ".join(cmd), flush=True)
    subprocess.call(cmd, cwd=VABAR, env=env)
    res = run_dir / name / "episode_results.jsonl"
    return [json.loads(l) for l in res.read_text().splitlines() if l.strip()] if res.is_file() else []


def write_rollouts(sources: list[tuple[Path, list[dict]]], dest: Path, ok=lambda r: bool(r.get("success"))) -> int:
    """dest/shard_0.hdf5 from the capture tapes of SOURCES ([(vabar run dir, its rows)], an episode taken from the
    first source that has it); written to shard_0.part and renamed, so it appears complete or not at all."""
    import h5py
    import numpy as np
    dest.mkdir(parents=True, exist_ok=True)
    n = 0
    tmp = dest / "shard_0.part"
    with h5py.File(tmp, "w") as h:
        for run_dir, r in ((d, r) for d, rs in sources for r in rs):
            if r.get("close_kind") == "error":
                continue
            ep = int(r["episode_id"])
            if f"ep_{ep}" in h:
                continue
            cap = run_dir / str(ep) / "capture.npz"
            if not cap.is_file():
                cap = next(iter(run_dir.glob(f"shards/*/{ep}/capture.npz")), None)
            if cap is None:
                continue
            z = np.load(cap)
            sel = np.nonzero(z["step"] % 6 == 0)[0]
            g = h.create_group(f"ep_{ep}")
            g.create_dataset("states", data=z["joint_q"][sel].astype(np.float32))
            steps = cap.parent / "steps.npz"
            if steps.is_file():
                a = np.load(steps)["action"]
                g.create_dataset("actions", data=a[np.minimum(np.maximum(z["step"][sel] - 1, 0), len(a) - 1)])
            g.attrs.update(seed=ep, success=ok(r), vabar_success=bool(r.get("success")),
                           steps=int(r.get("episode_length") or 0))
            n += 1
    os.replace(tmp, dest / "shard_0.hdf5")
    return n


def drop_raw(run_dir: Path, keep: set[int]) -> None:
    """Delete the raw VABAR episode folders (state tapes, contacts) of episodes not in KEEP."""
    import shutil
    for d in list(run_dir.glob("*/shards/*/*")) + list(run_dir.glob("*/*")):
        if d.is_dir() and d.name.isdigit() and int(d.name) not in keep and (d / "capture.npz").exists():
            shutil.rmtree(d, ignore_errors=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", default="scissors_level1")
    p.add_argument("--arch", default="act", choices=["act"])
    p.add_argument("--ckpt", required=True)
    p.add_argument("--split",  # heldout = the held-out evaluation scenes
                   default="heldout")
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--n-action-steps", type=int, default=0)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--record", type=int, default=0, help="keep the raw episode folders of the first K dev episodes")
    p.add_argument("--out", required=True)
    p.add_argument("--condition", default="")
    p.add_argument("--data", default="")
    a = p.parse_args()
    if a.arch != "act":
        raise SystemExit("this adapter evaluates ACT (policies/act) checkpoints")
    task = a.task if "/" in a.task else f"tool_hanging/{a.task}"
    eps = scenes(a.split, a.start, a.n)
    out = Path(a.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    run_dir = out.parent / (out.stem + "_runs")
    lowdim = a.split == "dev"          # every dev episode keeps its low-dimensional record; heldout keeps none
    keep_raw = set(eps[:max(0, min(a.record, len(eps)))]) if lowdim else set()
    rows = run(task, eps, a, run_dir, "main", lowdim)
    by = {int(r["episode_id"]): r for r in rows}
    redo = [e for e in eps if e not in by or by[e].get("close_kind") == "error"]
    rerun = []
    if redo:   # errored episodes (e.g. a renderer out of memory) are run once more, not counted as failures
        rerun = run(task, redo, a, run_dir, "rerun", lowdim)
        for r in rerun:
            by[int(r["episode_id"])] = r
    release = os.environ.get("REQUIRE_RELEASE", "1") == "1"

    def ok(r):
        if not release:
            return bool(r.get("success"))
        return bool(r.get("success")) and str(r.get("termination_reason") or "").startswith("released success")
    k_rec = 0
    if lowdim:   # an episode run twice is recorded from its scored (second, rerun) run
        k_rec = write_rollouts([(run_dir / "rerun", rerun), (run_dir / "main", rows)], out.parent / "rollouts", ok)
        drop_raw(run_dir, keep_raw)
        print(f"recorded {k_rec} runs (low-dim) -> {out.parent / 'rollouts'}", flush=True)
    per = [{"seed": e, "success": ok(by.get(e, {})), "vabar_success": bool(by.get(e, {}).get("success")),
            "steps": int(by.get(e, {}).get("episode_length") or 0), "close_kind": by.get(e, {}).get("close_kind", "missing"),
            "termination_reason": by.get(e, {}).get("termination_reason"), "error": by.get(e, {}).get("error")} for e in eps]
    k = sum(x["success"] for x in per)
    res = {"benchmark": "vabar", "task": task, "arch": a.arch, "ckpt": str(a.ckpt), "split": a.split, "n": len(eps),
           "success": k / len(eps), "successes": k, "missing": sum(e not in by for e in eps), "seeds": eps,
           "per_episode": per, "condition": a.condition, "data": a.data,
           "horizon": int(os.environ.get("EVAL_MAX_STEPS", "3000")), "n_action_steps": a.n_action_steps or 20,
           "stop_after_success_steps": int(os.environ.get("STOP_AFTER_SUCCESS_STEPS", "120")),
           "require_release": release,
           "recorded_lowdim": k_rec, "recorded": len(keep_raw)}
    bad = [x["seed"] for x in per if x["close_kind"] in ("missing", "error")]
    res["errors_or_missing"] = bad
    out.write_text(json.dumps(res, indent=1))
    print(f"{a.split}: {k}/{len(eps)} = {k / len(eps):.3f}", flush=True)
    if bad and len(bad) > len(eps) // 10:
        sys.exit(f"{len(bad)} of {len(eps)} episodes errored or missing (see the VABAR log above; the RTX renderer needs a GPU with RT cores)")


if __name__ == "__main__":
    main()
