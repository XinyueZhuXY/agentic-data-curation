#!/usr/bin/env python
"""Collect demos from GaP privileged code on ManiSkill3 LiftPegUpright-v1.

    python -m benchmarks.maniskill.collect lift_peg_upright PROGRAM_DIR N OUT.hdf5 --seed-start S [--workers W]
        [--action-noise SIGMA] [--perturb SPEC ...] [--perturb-share P] [--check [N]] [--max-attempts M]

PROGRAM_DIR holds workflow/ (a GaP graph: workflow.json, scripts/, checkpoints/), optionally skills/ (skill bundles
searched before the registries in GAP_SKILL_REGISTRIES) and gap_program.json
({"step_objects": {"<node>": "<actor>"}}). Runs under an interpreter with GaP and mani_skill 3.0.0b15 (SAPIEN
3.0.0b1, CPU PhysX) with one GPU visible for the cameras; the graph runs through sim_adapters/backends/maniskill.

The graph runs in the profile $GAP_GRAPH_PROFILE names, default vision (base_camera at 512x512 RGB + metric depth +
calibration, proprioception, robot.* / motion.* tools and the perception tools of the skill registry; hybrid adds the
read-only sim.* tools). The scene
is env.reset(seed) with seed = S, S+1, ...; every control step records the normalized pd_ee_delta_pose action sent to
env.step (what the policy outputs), the simulator state and the GaP node running (innermost node started last). An
episode ends at the first control step where ManiSkill's own success check holds; the graph's remaining steps are not
run. Attempts go on in rounds until N episodes succeed or M attempts are spent (default 1.5 N + 16); only successful
episodes are kept, the first N by seed.

Policy observations are then rendered at 128x128 in the policy's environment (obs rgb, sensor shader "default", CPU
simulation): every recorded simulator state is re-rendered (render_states.py: reset(seed), set_state_dict(state_t),
get_obs()); an episode is kept only if its last state passes the success check.

demo.hdf5, per demo (20 Hz, one row per control step): actions [T,7], obs/base_camera_image [T,128,128,3] uint8,
obs/qpos [T,9], obs/qvel [T,9], obs/tcp_pose [T,7] (the policy's state = qpos|qvel|tcp_pose), states [T,57] (flat
simulator state before each action: peg, table-workspace (13 each: position, quaternion wxyz, linear and angular
velocity), then the robot (31: root pose and velocity, 9 joint positions, 9 joint velocities)), final_state [57],
step_index [T] into attr step_names (the GaP node running; a node's k-th visit, k >= 2, is "node#k"), attrs seed,
num_samples.

--check: run N episodes, keep nothing, print `K/A succeeded`. A collect prints `attempts A kept K`.
  --seeds A,B,..   (check) run exactly these scenes, in this order (N = their count).
  --record K [--record-out FILE]   (check) keep the first K episodes and every failed one (the first 50 in seed order)
                   in FILE (default OUT) as data/ep_<seed>: the demos' layout (policy frames re-rendered, clean
                   actions, executed_actions, states, step_index/step_names, perturbed) + attrs seed, success.

Recovery demos (benchmarks/robosuite_common/perturb.py semantics, applied between the graph and env.step):
  --action-noise SIGMA    execute clean + N(0, SIGMA^2) on the 6 pose dims of the normalized action (1 unit = 0.1 m
                          or 0.1 rad; clipped to [-1, 1]); the gripper is not noised. `actions` records the graph's
                          clean command; the executed one is in `executed_actions`.
  --perturb STEP:hand:MM[:DIR[:STEPS]]   when the graph first enters node STEP (node id, node name or subgraph name),
                          push the hand MM mm (DIR side|up|down|any) over STEPS control steps (default 10): the
                          commanded position is offset by w_k * MM (w ramps 0->1 over 3 steps, holds, ramps out over
                          the last 3; MM mm = MM/100 action units), so the hand is held MM mm off the graph's goal and
                          released (measured: 8/18/28 mm at the hold's end for 10/20/30; per-step increments summing
                          to MM were cancelled by the graph's next commands: 1-3 mm). Labels stay clean.
  --perturb STEP:object:MM[:DIR]   move the object MM mm once (velocity zeroed) right before the next control step.
                          The object is step_objects[STEP] if given, else the peg.
  --perturb-share P       share of episodes perturbed (default 1; drawn per scene from the seed).
Per demo then also: executed_actions [T,7], perturbed [T], attr perturbations (json). Both always print
`perturbed episodes completed P/Q` (robosuite_common/perturb.py episodes_line; 0/0 without --perturb). Working files:
OUT's folder /_work.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
POS_SCALE_MS = 0.1   # metres per unit of ManiSkill's normalized pd_ee_delta_pose position action (hand pushes)
DEFAULT_OBJECT = "peg"
# per task: env id, harness task spec, seed block reserved for privileged-code authoring and the held-out scenes, horizon
TASKS = {
    "lift_peg_upright": dict(env_id="LiftPegUpright-v1", spec=REPO / "sim_adapters" / "tasks" / "maniskill" / "lift_peg_upright.json",
                             reserved=(185_000_000, 186_000_000), horizon=100),
}
NO_NODE = "(no node)"
RAW_ENV_KWARGS = {
    "obs_mode": "none", "control_mode": "pd_ee_delta_pose", "render_mode": "rgb_array", "reward_mode": "dense",
    "sensor_configs": {"shader_pack": "default"}, "human_render_camera_configs": {"shader_pack": "default"},
    "viewer_camera_configs": {"shader_pack": "default"}, "sim_backend": "auto"}


class _EpisodeOver(Exception):
    """Raised into the graph at the first successful step."""


# ---------------------------------------------------------------- graph episodes (one env per worker process)
_W: dict = {}


def _np(x):
    import torch
    return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


def _state_dict(u):
    def conv(d):
        return {k: conv(v) for k, v in d.items()} if isinstance(d, dict) else _np(d)[0].astype(np.float32)
    return conv(u.get_state_dict())


def _init(cfg: dict) -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from gap.runtime import tracing
    from sim_adapters import profiles
    from sim_adapters.backends.base import load_backend
    from sim_adapters.backends.maniskill import backend as msb
    from sim_adapters.spec import load_task_spec

    task = load_task_spec(Path(cfg["task_spec"]))
    regs = [Path(r) for r in cfg["extra_skills"]] + profiles.skill_paths(task)
    profiles.configure_task_profile(task, profiles.run_profile("vision"), regs)   # the released programs: vision
    backend = load_backend(task)
    width, height = profiles.camera_size(task, 512, 512)
    # render_gpu 0: the job sees exactly one GPU (CUDA_VISIBLE_DEVICES), SAPIEN's cuda:0
    env = backend.make_env(render=True, camera=profiles.cameras(task, "base_camera")[0], width=width, height=height,
                           render_gpu=0)
    rec: dict = {"over": True}
    running: list[str] = []

    start0, end0 = tracing.DagTrace.start_node, tracing.DagTrace.end_node

    def end_node(trace, name, *a, **k):
        if name in running:
            del running[len(running) - 1 - running[::-1].index(name)]
        return end0(trace, name, *a, **k)

    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from benchmarks.maniskill.moves import move_actor
    from benchmarks.robosuite_common import perturb

    perturb.POS_SCALE = POS_SCALE_MS   # this process only: a push of d m = d / 0.1 units of the ManiSkill action

    def move_object(u, name, dx):   # perturb.Perturber's object move, on the ManiSkill scene
        moved = move_actor(u, name or DEFAULT_OBJECT, dx)
        if moved:
            rec["moves"].append({"t": len(rec["actions"]), "actor": moved, "dx": [float(v) for v in dx]})
        return moved

    perturb.move_object = move_object
    objects = cfg.get("step_objects") or {}

    class OffsetPerturber(perturb.Perturber):
        """Hand pushes as an offset of the hand's goal: pd_ee_delta_pose sets the goal from the CURRENT hand pose each
        step and the graph's servo commands target - current, so the base Perturber's per-step increments (sum = MM)
        were cancelled by the next command (measured 1-3 mm for 10-30 mm). Here every push step adds w_k * MM (w = 1
        between 3-step ramps in/out) to the commanded position, i.e. the hand is held MM mm away from where the graph
        steers it, then released, as on the absolute-target benchmarks (SimScale, VABAR)."""

        def execute(self, action, raw_env, t):
            hands = [(s, o) for s, o in self.pending if s.kind in perturb.HANDS]
            self.pending = [(s, o) for s, o in self.pending if s.kind not in perturb.HANDS]
            for s, _ in hands:   # as the base class (direction draw, log entry), with offsets instead of increments
                dx = perturb.direction(s.dir, self.rng) * s.mm / 1000.0
                self.log.append({"step_name": s.step, "kind": s.kind, "mm": s.mm, "dir": s.dir, "t": t,
                                 "vector_mm": np.round(dx * 1000.0, 2).tolist(), "steps": s.steps, "arm": 0,
                                 "mode": "goal_offset"})
                w = perturb._weights(s.steps)
                self.running.append({"arm": 0, "per": [wk * dx / perturb.POS_SCALE for wk in w], "k": 0})
            return super().execute(action, raw_env, t)


    def node_started(name):
        pert = rec.get("pert")
        if pert is not None and not rec["over"]:
            parts = name.split(".")
            aliases = tuple(dict.fromkeys([parts[-1], parts[0]] if len(parts) > 1 else []))
            obj = objects.get(name) or next((objects[x] for x in aliases if x in objects), None) or DEFAULT_OBJECT
            pert.step_started(name, aliases, object_name=obj)

    def start_node(trace, name, *a, **k):
        running.append(name)
        node_started(name)
        return start0(trace, name, *a, **k)

    tracing.DagTrace.start_node, tracing.DagTrace.end_node = start_node, end_node
    original = msb.ManiSkillGapEnv._advance

    def advance(self, action):
        if rec["over"]:   # the episode has ended at its first success: nothing after it is run or recorded
            raise _EpisodeOver()
        if not rec["states"]:
            rec["states"].append(_state_dict(self.u))
        rec["nodes"].append(running[-1] if running else NO_NODE)
        clean = msb.maniskill_action(action)   # what original() sends: the graph's clean command
        t = len(rec["actions"])
        n_moves = len(rec["moves"])
        executed, pushed = rec["pert"].execute(clean, self.u, t)   # object moves happen here, before the step
        executed = executed.astype(np.float32)
        real_step = self.env.step

        def step(ms):
            assert np.array_equal(np.asarray(ms), clean), "the backend's action mapping changed"
            return real_step(executed)

        self.env.step = step   # instance attribute: original() steps the executed action
        try:
            original(self, action)
        finally:
            del self.env.step
        rec["actions"].append(np.asarray(self.last_maniskill_action, dtype=np.float32).copy())
        rec["executed"].append(executed)
        rec["perturbed"].append(bool(pushed) or len(rec["moves"]) > n_moves)
        rec["states"].append(_state_dict(self.u))
        if self.task_completed():
            rec["over"] = True
            raise _EpisodeOver()

    msb.ManiSkillGapEnv._advance = advance
    specs = [perturb.Spec.parse(x) for x in cfg.get("perturb", [])]
    _W.update(backend=backend, env=env, rec=rec, running=running, trace_dir=cfg["trace_dir"], graph=cfg["graph"],
              horizon=int(cfg["horizon"]),
              specs=specs, share=float(cfg.get("perturb_share", 1.0)), noise=float(cfg.get("action_noise", 0.0)),
              record=bool(cfg.get("record")), Perturber=OffsetPerturber)


def _episode(seed: int) -> dict:
    backend, env, rec, running = _W["backend"], _W["env"], _W["rec"], _W["running"]
    rec.clear()
    rng = np.random.default_rng(int(seed))   # per-scene draws, as robosuite_common/graph_collect.py
    specs = _W["specs"]
    active = bool(specs) and rng.random() < _W["share"]
    pert = _W["Perturber"](specs, active, rng, _W["noise"])
    rec.update(states=[], actions=[], executed=[], perturbed=[], moves=[], nodes=[], over=False, pert=pert)
    running.clear()
    config = {"horizon": _W["horizon"], "video_dir": None, "video_stride": 4, "trace_steps": 0, "trace_level": "none",
              "trace_dir": _W["trace_dir"]}
    t0 = time.time()
    err = None
    try:
        row = backend.run_one(env, "graph", Path(_W["graph"]), int(seed), config)
        err = None if row["success"] else row.get("termination_reason")
    except _EpisodeOver:
        pass
    except Exception as e:  # noqa: BLE001  (a crashed episode is a failed attempt)
        err = f"{type(e).__name__}: {e}"
    ok = bool(rec["over"]) and bool(backend.success(env))
    fired = active and any(rec["perturbed"])   # the push/move really happened (its node was reached)
    out = {"seed": int(seed), "success": ok, "steps": len(rec["actions"]),
           "reason": "first_success" if ok else (err or "graph ended without success"),
           "seconds": round(time.time() - t0, 1), "perturb_active": bool(active), "perturbed": bool(fired)}
    print(json.dumps(out), flush=True)
    if (ok or _W.get("record")) and rec["actions"]:   # record: privileged code check --record K keeps failed episodes too
        out.update(actions=np.stack(rec["actions"]), executed=np.stack(rec["executed"]), states=list(rec["states"]),
                   nodes=list(rec["nodes"]), perturbed_steps=np.array(rec["perturbed"], dtype=bool),
                   moves=list(rec["moves"]), perturbations=pert.attrs())
    rec["over"] = True
    return out


# ---------------------------------------------------------------- writing
def _write_states(group, states):
    for k in states[0]:
        if isinstance(states[0][k], dict):
            _write_states(group.create_group(k), [s[k] for s in states])
        else:
            group.create_dataset(k, data=np.stack([s[k] for s in states]))


def node_labels(nodes: list[str]) -> tuple[np.ndarray, list[str]]:
    """Per-step node -> (step_index, step_names): names in first-run order, a node's k-th visit (k >= 2) "node#k"."""
    visits: dict[str, int] = {}
    names: list[str] = []
    idx = np.zeros(len(nodes), dtype=np.int32)
    last, cur = None, None
    for t, n in enumerate(nodes):
        if n != last:
            visits[n] = visits.get(n, 0) + 1
            cur = n if visits[n] == 1 else f"{n}#{visits[n]}"
            if cur not in names:
                names.append(cur)
            last = n
        idx[t] = names.index(cur)
    return idx, names


def write_raw(work: Path, good: list[dict], env_id: str, horizon: int) -> None:
    import h5py
    episodes = []
    with h5py.File(work / "trajectory.h5", "w") as h5:
        for i, r in enumerate(good):
            g = h5.create_group(f"traj_{i}")
            T = len(r["actions"])
            assert len(r["states"]) == T + 1
            g.create_dataset("actions", data=r["executed"])   # what env.step got
            succ = np.zeros(T, dtype=bool)
            succ[-1] = True
            g.create_dataset("success", data=succ)
            g.create_dataset("terminated", data=succ.copy())
            g.create_dataset("truncated", data=np.zeros(T, dtype=bool))
            _write_states(g.create_group("env_states"), r["states"])
            episodes.append({"episode_id": i, "episode_seed": r["seed"], "control_mode": "pd_ee_delta_pose",
                             "elapsed_steps": T, "reset_kwargs": {"options": {}, "seed": r["seed"]}, "success": True})
    meta = {"env_info": {"env_id": env_id, "env_kwargs": RAW_ENV_KWARGS, "max_episode_steps": horizon},
            "source_type": "gap_graph", "source_desc": "GaP privileged code, first-success truncation",
            "episodes": episodes}
    (work / "trajectory.json").write_text(json.dumps(meta, indent=1))


def render(work: Path, procs: int, horizon: int) -> Path:
    """The policy's frames and state re-rendered from every recorded simulator state (render_states.py)."""
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    out = work / "trajectory.rendered.h5"
    for f in (out, out.with_suffix(".json")):
        f.unlink(missing_ok=True)
    cmd = [sys.executable, "-I", str(HERE / "render_states.py"), str(work / "trajectory.h5"), str(out),
           "--num-procs", str(procs), "--max-episode-steps", str(horizon)]
    print(" ".join(cmd), flush=True)
    with open(work / "render.log", "w") as log:
        rc = subprocess.run(cmd, cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    if rc:
        raise SystemExit(f"render_states failed (exit {rc}): {work / 'render.log'}")
    return out


def _program_cfg(program: Path) -> dict:
    for name in ("gap_program.json",):
        if (program / name).is_file():
            return json.loads((program / name).read_text())
    return {}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("task")
    p.add_argument("program")
    p.add_argument("n", nargs="?", type=int, default=0)
    p.add_argument("out", nargs="?", default="")
    p.add_argument("--seed-start", type=int, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--action-noise", type=float, default=0.0)
    p.add_argument("--perturb", action="append", default=[])
    p.add_argument("--perturb-share", type=float, default=1.0)
    p.add_argument("--check", type=int, nargs="?", const=-1, default=0)
    p.add_argument("--max-attempts", type=int, default=0)
    p.add_argument("--seeds", default="", help="check: run exactly these scene seeds (A,B,..), in this order")
    p.add_argument("--record", type=int, default=0, help="check: keep the first K episodes and every failed one "
                   "(up to 50) in --record-out (default OUT) as data/ep_<seed>")
    p.add_argument("--record-out", default="")
    a = p.parse_args()
    sys.path.insert(0, str(REPO))
    from benchmarks.robosuite_common.perturb import Spec
    try:
        [Spec.parse(x) for x in a.perturb]
    except ValueError as e:
        raise SystemExit(str(e))
    if not 0.0 <= a.action_noise <= 1.0 or not 0.0 < a.perturb_share <= 1.0:
        raise SystemExit("--action-noise must be in [0, 1] (action units), --perturb-share in (0, 1]")
    if a.task not in TASKS:
        raise SystemExit(f"unknown task {a.task} (have {sorted(TASKS)})")
    T = TASKS[a.task]
    program = Path(a.program).resolve()
    graph = program / "workflow"
    if not (graph / "workflow.json").is_file():
        raise SystemExit(f"{a.program}: no workflow/workflow.json (GaP privileged code)")
    if a.check == -1:
        a.check = a.n
    n = a.check if a.check > 0 else a.n
    if n < 1:
        raise SystemExit("N must be >= 1")
    max_att = a.max_attempts or (n if a.check else int(math.ceil(n * 1.5)) + 16)
    listed = [int(x) for x in a.seeds.split(",") if x.strip()]
    if listed and not a.check:
        raise SystemExit("--seeds is for code checks (--check)")
    if listed:
        n = max_att = len(listed)
    if not 0 <= a.record <= 50:
        raise SystemExit("--record K: 0..50")
    if any(T["reserved"][0] <= s_ < T["reserved"][1] for s_ in listed) or (
            not listed and a.seed_start < T["reserved"][1] and a.seed_start + max_att > T["reserved"][0]):
        raise SystemExit("those scenes are reserved for the held-out split: choose other seeds")
    out = Path(a.out).resolve() if a.out else Path.cwd() / "check.hdf5"
    work = out.parent / "_work"
    work.mkdir(parents=True, exist_ok=True)
    extra = [str(program / "skills")] if (program / "skills").is_dir() else []
    extra += [x for x in os.environ.get("GAP_SKILL_REGISTRIES", "").split(os.pathsep) if x]
    cfg = {"graph": str(graph), "task_spec": str(T["spec"]),
           "trace_dir": str(work / "traces"), "horizon": T["horizon"], "extra_skills": extra,
           "action_noise": a.action_noise, "perturb": list(a.perturb), "perturb_share": a.perturb_share,
           "step_objects": _program_cfg(program).get("step_objects", {}), "record": bool(a.check and a.record)}
    workers = max(1, min(a.workers, max_att))

    rows: list[dict] = []
    next_seed = a.seed_start
    with mp.get_context("spawn").Pool(workers, initializer=_init, initargs=(cfg,)) as pool:
        while True:
            ok = sum(r["success"] for r in rows)
            want = (n - len(rows)) if a.check else (n - ok)
            left = max_att - len(rows)
            if want <= 0 or left <= 0:
                break
            k = min(left, want if a.check else int(math.ceil(want * 1.1)) + 2)
            seeds = listed if listed else list(range(next_seed, next_seed + k))
            next_seed += k
            rows += pool.map(_episode, seeds, chunksize=1)
    order = {s_: i for i, s_ in enumerate(listed)}
    rows.sort(key=lambda r: order.get(r["seed"], r["seed"]) if listed else r["seed"])
    big = ("actions", "executed", "states", "nodes", "perturbed_steps", "moves", "perturbations")
    (work / "attempts.jsonl").write_text("".join(json.dumps({k: v for k, v in r.items() if k not in big}) + "\n"
                                                 for r in rows))
    good = [r for r in rows if r["success"]]

    def pert_note(rs):   # robosuite_common/perturb.py episodes_line, over the attempts counted (always printed)
        from benchmarks.robosuite_common.perturb import episodes_line
        return episodes_line(sum(r["perturbed"] and r["success"] for r in rs), sum(r["perturbed"] for r in rs),
                             sum(r["perturb_active"] and not r["perturbed"] for r in rs))

    if a.check:
        if a.record:
            record_check(rows, a.record, Path(a.record_out).resolve() if a.record_out else out, work, T, workers)
        print(f"check {a.task}: {len(good)}/{len(rows)} succeeded; {pert_note(rows)}", flush=True)
        return
    good = good[:n]
    if not good:
        print(f"attempts {len(rows)} kept 0", flush=True)
        raise SystemExit("no successful episode")
    write_raw(work, good, T["env_id"], T["horizon"])
    procs = max(1, min(workers, len(good)))
    rendered = render(work, procs, T["horizon"])   # object moves and noise are in the recorded states

    # keep an episode only if the rendered file carries the collected actions and states and ends in success
    import h5py
    from benchmarks.maniskill.ms3_to_demo import convert, flat_states
    meta = json.loads(rendered.with_suffix(".json").read_text())
    by_seed = {r["seed"]: r for r in good}
    keep, dropped = [], []
    with h5py.File(rendered, "r") as f:
        for e in sorted(meta["episodes"], key=lambda e: e["episode_id"]):
            t = f[f"traj_{e['episode_id']}"]
            r = by_seed[int(e["episode_seed"])]
            same = t["actions"].shape == r["executed"].shape and float(np.abs(t["actions"][()] - r["executed"]).max()) == 0.0
            if same and "env_states" in t:
                rep_states = flat_states(t["env_states"])
                raw = np.stack([np.concatenate([st[kind][nm] for kind in ("actors", "articulations") if kind in st
                                                for nm in sorted(st[kind])]) for st in r["states"]]).astype(np.float32)
                same = rep_states.shape == raw.shape and np.array_equal(rep_states, raw)
            if same and bool(t["success"][-1]):
                keep.append(e)
            else:
                dropped.append(int(e["episode_seed"]))
    if dropped:
        print(f"note: {len(dropped)} episodes did not re-render consistently and were dropped: {dropped}", flush=True)

    def labels(k, e, d):
        r = by_seed[int(e["episode_seed"])]
        idx, names = node_labels(r["nodes"])
        assert len(idx) == d["actions"].shape[0] == len(r["actions"])
        assert np.array_equal(d["actions"][()], r["executed"])
        d["actions"][...] = r["actions"]   # the label: the graph's clean command (= executed when unperturbed)
        d.create_dataset("executed_actions", data=r["executed"])
        d.create_dataset("perturbed", data=r["perturbed_steps"])
        d.attrs["perturbations"] = r["perturbations"]
        d.create_dataset("step_index", data=idx)
        d.attrs["step_names"] = json.dumps(names)

    tmp = out.with_name(out.name + ".part")
    lens = convert(rendered, tmp, keep, per_demo=labels)
    with h5py.File(tmp, "a") as f:
        f["data"].attrs["source"] = f"GaP graph {graph.parent.name}"
        f["data"].attrs.update({"action_noise": a.action_noise, "perturb": json.dumps(a.perturb),
                                "perturb_share": a.perturb_share})
    tmp.replace(out)
    last = max(int(e["episode_seed"]) for e in keep) if keep else a.seed_start
    used = [r for r in rows if r["seed"] <= last]
    extra_n = len(rows) - len(used)
    print(f"wrote {out}: {len(lens)} demos, {sum(lens)} frames", flush=True)
    print(f"attempts {len(used)} kept {len(lens)}"
          + (f" ({extra_n} more scenes ran in the same round, not counted)" if extra_n else ""), flush=True)
    print(pert_note(used), flush=True)


def record_check(rows: list[dict], k: int, dest: Path, work: Path, T: dict, workers: int) -> None:
    """Check --record K: the first K episodes and every failed one (the first 50 in seed order) into DEST as
    data/ep_<seed>, the demos' layout (policy frames obs/base_camera_image, clean actions, executed_actions, states,
    step_index + step_names, perturbed, perturbations) plus attrs seed and success: `fx video --check JOB --seed S`."""
    import h5py
    want = rows[:k] + [r for r in rows[k:] if not r["success"]][:50]
    recs = [r for r in want if "actions" in r]   # an episode that crashed before its first step has nothing to show
    if not recs:
        print("recorded 0 episodes (none ran a step)", flush=True)
        return
    rw = work / "record"
    rw.mkdir(parents=True, exist_ok=True)
    write_raw(rw, recs, T["env_id"], T["horizon"])
    rendered = render(rw, max(1, min(workers, len(recs))), T["horizon"])
    from benchmarks.maniskill.ms3_to_demo import convert
    meta = json.loads(rendered.with_suffix(".json").read_text())
    by_seed = {r["seed"]: r for r in recs}

    def labels(_k, e, d):
        r = by_seed[int(e["episode_seed"])]
        idx, names = node_labels(r["nodes"])
        d["actions"][...] = r["actions"]
        d.create_dataset("executed_actions", data=r["executed"])
        d.create_dataset("perturbed", data=r["perturbed_steps"])
        d.attrs["perturbations"] = r["perturbations"]
        d.create_dataset("step_index", data=idx)
        d.attrs["step_names"] = json.dumps(names)
        d.attrs["success"] = bool(r["success"])

    eps = sorted(meta["episodes"], key=lambda e: e["episode_id"])   # = recs order (write_raw)
    tmp = dest.with_name(dest.name + ".part")
    convert(rendered, tmp, eps, per_demo=labels)
    with h5py.File(tmp, "a") as f:
        for i, e in enumerate(eps):
            f.move(f"data/demo_{i}", f"data/ep_{int(e['episode_seed'])}")
        f["data"].attrs["recorded"] = json.dumps([int(e["episode_seed"]) for e in eps])
    tmp.replace(dest)
    print(f"recorded {len(eps)} episodes in {dest} (data/ep_<seed>)", flush=True)


if __name__ == "__main__":
    main()
