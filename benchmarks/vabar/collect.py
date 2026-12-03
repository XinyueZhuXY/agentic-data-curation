#!/usr/bin/env python
"""Collect demos from GaP privileged code on VABAR tool_hanging (RoboSimStudio / Newton).

    python -m benchmarks.vabar.collect TASK PROGRAM_DIR N OUT.hdf5 --seed-start S [--workers W] [--action-noise SIGMA]
        [--perturb SPEC ...] [--perturb-share P] [--check] [--max-attempts M] [--render-workers R]

TASK = scissors_level1 (tool_hanging/<TASK>). PROGRAM_DIR holds workflow/ (a GaP graph). Run under VABAR's
interpreter (VABAR_ROOT/.venv/bin/python) with one GPU in CUDA_VISIBLE_DEVICES.

The graph runs as VABAR's cell protocol runs graphs (`python -m vabar run --solve graph`, fleet waves of 8 worlds,
2 workers, lockstep clock, on-demand RTX observations, --motion curobo --no-privileged --perception vision
--no-suite-tools --settle-steps 60, budget COLLECT_MAX_STEPS control steps (default 8500)), with RoboSimStudio's state
recorder and --capture-state (per control step: joint targets, joint_q, body poses; graph tool spans with their GaP
node). Episode ids S, S+1, ... (VABAR samples the scene from seed + episode). Attempts go on in rounds until N
episodes succeed or M attempts are spent; only successful episodes are kept (first N by episode id).

The policy's observations are then rendered from the recorded states (render_offline.py: the policy's camera rig,
POLICY_CAMERAS, 320x180 RTX) and written by build_demos.py: per demo (10 Hz, one row per frame at control steps
0, 6, 12, ...): obs/<cam>_rgb, obs/state (14: both arms' joints + gripper), actions (14: the joint_position target
6 steps later), states (joint_q), step_index into attr step_names (the GaP node running), attrs seed, steps.
OUT is what the ACT trainer reads.

--check N: run N episodes, keep nothing, print `K/A succeeded`. Collect prints `attempts A kept K`.
  --seeds A,B,..   (check) run exactly these episodes (scene seeds), in this order (N = their count).
  --record K [--record-out FILE]   (check) the first K episodes and every failed one (the first 50 in seed order) are
                   rendered like collected demos (render_offline.py + build_demos.py --check-record) into FILE
                   (default OUT) as data/ep_<seed>: the demos' layout (obs/<cam>_rgb, actions, states, step_index ...)
                   plus attr success, for `fx video --check JOB --seed S`.

Noise and pushes (benchmarks/robosuite_common/perturb.py semantics on absolute joint targets, as
benchmarks/yamlab/collect.py; implemented in perturb_hook.py, installed in the run's processes through
perturb_site/sitecustomize.py only when one of these flags is given):
  --action-noise SIGMA   execute clean + N(0, SIGMA^2) rad on the 12 arm joint targets of every 60 Hz control step (grippers
                         not noised; clipped to the joint limits). The recorded action stays the privileged code's clean target
                         (DART-style: the following frames show the recovery). SIGMA in [0, 0.2].
  --perturb STEP:hand|hand_left|hand_right:MM[:DIR[:STEPS]]   when the graph first enters node STEP (node id, or its last /
                         first dotted part, as in the demos' step_names: e.g. grasp.lift, lift, or hang = the first node run
                         in the hang subgraph), push that hand's tool centre MM mm (DIR side|up|down|any, world frame;
                         `hand` = the arm that moved most over the last 10 steps) over STEPS control steps (default 10):
                         the joint offset of that displacement (orientation held; damped least squares on the twin's
                         forward kinematics at the clean target) ramps in over 3 steps, holds, and ramps out by the end.
  --perturb STEP:object:MM[:DIR]   move the scissors' free joint MM mm once (velocities zeroed) before the next step.
  --perturb-share P      share of episodes perturbed (default 1; drawn per scene: default_rng(episode).random() < P).
Noise and pushes act on the executed joint targets only (between the fleet's control stage and its physics step; the
clean targets are written back before the snapshot the recorder reads). Per demo then also: executed_actions [F,14] (the
target executed at the label's step), perturbed [F] (a push acted in the frame's 6 steps), attrs perturbations (JSON:
step_name, node, kind, mm, dir, t (60 Hz step), frame, vector_mm, arm, dq, steps, solver, tcp_mm), action_noise.
Both modes always print `perturbed episodes completed P/Q` (robosuite_common/perturb.py episodes_line: Q = episodes a push
or object move acted in, P = those that succeeded; 0/0 without --perturb). Without these flags nothing is installed;
executed_actions = actions and perturbed is all False.
Working files (tapes, renders): OUT's folder /_work. A one-step idle run first compiles the RTX renderer's pipelines
(several minutes on a machine's first run, seconds afterwards), so no graph observation waits on that compile.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
VABAR = Path(os.environ.get("VABAR_ROOT", "."))


def run_graph(task: str, graph: Path, episodes: list[int], run_dir: Path, name: str, workers: int,
              recovery: dict | None = None) -> list[dict]:
    """One fleet run of the graph over these episodes, recorded; returns the episode rows (with the noise / push
    hooks' perturb_active / perturbed / perturbations merged in when they are on)."""
    steps = os.environ.get("COLLECT_MAX_STEPS", "8500")
    cmd = [sys.executable, "-m", "vabar", "run", "--task", task, "--episodes", ",".join(map(str, episodes)),
           "--solve", "graph", "--graph", str(graph), "--allow-undeclared-graph", "--motion", "curobo",
           "--no-privileged", "--perception", "vision", "--no-suite-tools", "--settle-steps", "60",
           "--bus-timeout", "180", "--max-steps", steps, "--renderer", "rtx", "--clock", "lockstep",
           "--obs-render", "on-demand", "--num-worlds", str(min(8, len(episodes))), "--workers", str(workers),
           "--record", "--record-every", "1", "--capture-state", "--out", str(run_dir), "--name", name]
    print(" ".join(cmd), flush=True)
    env = None
    prow = run_dir / name / "perturb_rows.jsonl"
    if recovery:
        prow.unlink(missing_ok=True)
        env = dict(os.environ, PYTHONPATH=f"{HERE / 'perturb_site'}:{os.environ.get('PYTHONPATH', '')}",
                   VABAR_PERTURB_CFG=json.dumps({**recovery, "out": str(run_dir / name)}))
        print(f"VABAR_PERTURB_CFG={env['VABAR_PERTURB_CFG']}", flush=True)
    rc = subprocess.call(cmd, cwd=VABAR, env=env)
    res = run_dir / name / "episode_results.jsonl"
    if not res.is_file():
        raise SystemExit(f"graph run failed (exit {rc}), no {res}")
    rows = [json.loads(l) for l in res.read_text().splitlines() if l.strip()]
    if recovery:
        extra = {}
        if prow.is_file():
            for l in prow.read_text().splitlines():
                if l.strip():
                    r = json.loads(l)
                    extra[int(r["episode_id"])] = r
        for r in rows:
            e = extra.get(int(r["episode_id"]), {})
            r.update(perturb_active=bool(e.get("perturb_active", False)), perturbed=bool(e.get("perturbed", False)),
                     perturbations=e.get("perturbations", []))
    return rows


def warm_renderer(task: str, episode: int, run_dir: Path) -> None:
    """One idle control step of the task with the RTX renderer, so its ray-tracing pipelines are compiled (several
    minutes on a machine's first run; seconds once the driver's shader cache holds them) before a graph's first
    observation waits on a render with the bus timeout."""
    cmd = [sys.executable, "-m", "vabar", "run", "--config", "default", "--set", "runtime.obs_render=per-step",
           "--set", "runtime.clock=free", "--task", task, "--episodes", str(episode), "--solve", "idle",
           "--renderer", "rtx", "--max-steps", "1", "--out", str(run_dir), "--name", "warmup"]
    print(" ".join(cmd), flush=True)
    subprocess.call(cmd, cwd=VABAR, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def render(task: str, tapes: Path, episodes: list[int], rec: Path, out_dir: Path, workers: int) -> None:
    env = dict(os.environ, TAPE_RUN=str(tapes), RECORD_DIR=str(rec),
               PYTHONPATH=f"{HERE}:{os.environ.get('PYTHONPATH', '')}")
    cmd = [sys.executable, "-m", "vabar", "run", "--task", task, "--episodes", ",".join(map(str, episodes)),
           "--solve", "render_offline:Render", "--max-steps", "22000", "--renderer", "rtx", "--obs-render",
           "on-demand", "--clock", "lockstep", "--num-worlds", "1", "--workers", str(workers),
           "--out", str(out_dir), "--name", "render"]
    subprocess.call(cmd, cwd=VABAR, env=env)


def print_perturbed(rows: list[dict]) -> None:
    """`perturbed episodes completed P/Q` (robosuite_common/perturb.py episodes_line, printed always): Q = episodes in
    which a push or object move acted, P = those that succeeded; drawn episodes whose node never came are reported after."""
    import perturb_hook
    fired = [r for r in rows if r.get("perturbed")]
    missed = sum(1 for r in rows if r.get("perturb_active") and not r.get("perturbed"))
    print(perturb_hook.perturb_module().episodes_line(sum(1 for r in fired if r.get("success")), len(fired), missed),
          flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("task")
    p.add_argument("program")
    p.add_argument("n", nargs="?", type=int, default=0)
    p.add_argument("out", nargs="?", default="")
    p.add_argument("--seed-start", type=int, required=True)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--action-noise", type=float, default=0.0)
    p.add_argument("--perturb", action="append", default=[])
    p.add_argument("--perturb-share", type=float, default=1.0)
    p.add_argument("--check", type=int, nargs="?", const=-1, default=0)
    p.add_argument("--max-attempts", type=int, default=0)
    p.add_argument("--render-workers", type=int, default=4)
    p.add_argument("--seeds", default="", help="privileged code check: run exactly these episodes (scene seeds A,B,..), in this order")
    p.add_argument("--record", type=int, default=0, help="privileged code check: keep the first K episodes and every failed one "
                   "(up to 50) in --record-out (default OUT) as data/ep_<seed>, policy frames rendered")
    p.add_argument("--record-out", default="")
    a = p.parse_args()
    sys.path.insert(0, str(HERE))
    import perturb_hook
    try:
        [perturb_hook.perturb_module().Spec.parse(x) for x in a.perturb]
    except ValueError as exc:
        raise SystemExit(str(exc))
    if not 0.0 <= a.action_noise <= 0.2 or not 0.0 < a.perturb_share <= 1.0:
        raise SystemExit("--action-noise must be in [0, 0.2] rad, --perturb-share in (0, 1]")
    recovery = ({"action_noise": a.action_noise, "perturb": list(a.perturb), "perturb_share": a.perturb_share}
                if a.action_noise > 0 or a.perturb else None)
    task = a.task if "/" in a.task else f"tool_hanging/{a.task}"
    graph = Path(a.program).resolve() / "workflow"
    if not (graph / "workflow.json").is_file():
        raise SystemExit(f"{a.program}: no workflow/workflow.json (GaP privileged code)")
    n = a.check if a.check > 0 else a.n
    listed = [int(x) for x in a.seeds.split(",") if x.strip()]
    if listed and not a.check:
        raise SystemExit("--seeds is for code checks (--check)")
    if not 0 <= a.record <= 50:
        raise SystemExit("--record K: 0..50")
    if listed:
        n = len(listed)
    if n < 1:
        raise SystemExit("N must be >= 1")
    out = Path(a.out).resolve() if a.out else Path.cwd() / "check.hdf5"
    work = out.parent / "_work"
    work.mkdir(parents=True, exist_ok=True)
    workers = max(1, min(2, a.workers))   # 2 fleet workers of 8 worlds fill one 48 GB GPU (cuRobo + perception)

    warm_renderer(task, listed[0] if listed else a.seed_start, work)
    rows, next_ep, rnd = [], a.seed_start, 0
    max_att = len(listed) if listed else a.max_attempts or (n if a.check else int(math.ceil(n * 1.5)) + 16)
    while True:
        ok = sum(bool(r.get("success")) for r in rows)
        want = n - ok if not a.check else n - len(rows)
        left = max_att - len(rows)
        if want <= 0 or left <= 0:
            break
        k = min(left, want if a.check else int(math.ceil(want * 1.1)) + 4)
        eps = listed if listed else list(range(next_ep, next_ep + k))
        next_ep += k
        rows += run_graph(task, graph, eps, work, f"collect_{rnd}", workers, recovery)
        rnd += 1
    ok_eps = sorted(int(r["episode_id"]) for r in rows if r.get("success"))
    keys = ("episode_id", "success", "reward", "episode_length", "close_kind")
    if recovery:
        keys += ("perturb_active", "perturbed", "perturbations")
    (work / "attempts.json").write_text(json.dumps([{k: r.get(k) for k in keys} for r in rows]))
    if a.check:
        if a.record:
            order = {e: i for i, e in enumerate(listed)}
            rows_o = sorted(rows, key=lambda r: order.get(int(r["episode_id"]), int(r["episode_id"])))
            want = [int(r["episode_id"]) for r in rows_o[:a.record]] + \
                   [int(r["episode_id"]) for r in rows_o[a.record:] if not r.get("success")][:50]
            record_check(task, graph, work, rnd, want, Path(a.record_out) if a.record_out else out, a.render_workers,
                         recovery)
        print_perturbed(rows)
        print(f"{len(ok_eps)}/{len(rows)} succeeded", flush=True)
        return
    keep = ok_eps[:n]
    rec = work / "rec"
    for i in range(rnd):   # each round's tapes, rendered from its own run dir
        run = work / f"collect_{i}"
        mine = sorted(int(json.loads(l)["episode_id"]) for l in (run / "episode_results.jsonl").read_text().splitlines()
                      if l.strip() and json.loads(l)["success"])
        mine = [e for e in mine if e in keep]
        for attempt in range(3):   # the RTX renderer sometimes fails a worker's first episode ("render var did not resolve"): retry those
            todo = [e for e in mine if not (rec / f"ep{e:07d}_offline.npz").exists()]
            if not todo:
                break
            render(task, run, todo, rec, work, a.render_workers)
    cmd = [sys.executable, str(HERE / "build_demos.py"), str(rec), str(out), "--n", str(n), "--compression", "none",
           "--task", task, "--source", f"graph {graph}"]
    if recovery:
        cmd += ["--recovery", json.dumps(recovery)]
    subprocess.check_call(cmd)
    built = json.loads(Path(str(out) + ".json").read_text())
    # attempts = the episodes up to the last one kept; episodes run past it (a wave runs 8 scenes at once) are reported
    # separately and not counted
    kept_eps = [e["episode"] for e in built.get("episodes", [])]
    used = [r for r in rows if kept_eps and int(r["episode_id"]) <= max(kept_eps)]
    extra = len(rows) - len(used)
    print_perturbed(used)
    print(f"attempts {len(used)} kept {built['kept']}" + (f" ({extra} more scenes ran in the same waves, not counted)" if extra else ""), flush=True)
    if built["kept"] < len(keep):
        print(f"note: {len(keep) - built['kept']} successful episodes could not be rendered from their tapes", flush=True)


def record_check(task: str, graph: Path, work: Path, rounds: int, want: list[int], dest: Path, render_workers: int,
                 recovery: dict | None) -> None:
    """Check --record K: the chosen episodes' policy frames rendered from their tapes (as a collect) and written
    to DEST as data/ep_<seed> (the demos' layout + attr success) for `fx video --check JOB --seed S`."""
    rec = work / "rec_check"
    for i in range(rounds):
        run = work / f"collect_{i}"
        mine = sorted(int(json.loads(l)["episode_id"]) for l in (run / "episode_results.jsonl").read_text().splitlines()
                      if l.strip() and int(json.loads(l)["episode_id"]) in want)
        for attempt in range(3):   # the RTX renderer sometimes fails a worker's first episode: retry those
            todo = [e for e in mine if not (rec / f"ep{e:07d}_offline.npz").exists()]
            if not todo:
                break
            render(task, run, todo, rec, work, render_workers)
    cmd = [sys.executable, str(HERE / "build_demos.py"), str(rec), str(dest), "--n", str(len(want)), "--compression", "none",
           "--task", task, "--source", f"graph {graph}", "--check-record", "--episodes", ",".join(map(str, want))]
    if recovery:
        cmd += ["--recovery", json.dumps(recovery)]
    subprocess.check_call(cmd)
    built = json.loads(Path(str(dest) + ".json").read_text())
    print(f"recorded {built['kept']} episodes in {dest} (data/ep_<seed>)"
          + (f"; {len(want) - built['kept']} could not be rendered from their tapes" if built["kept"] < len(want) else ""),
          flush=True)


if __name__ == "__main__":
    main()
