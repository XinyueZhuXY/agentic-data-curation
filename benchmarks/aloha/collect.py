#!/usr/bin/env python
"""Collect demos from GaP graph privileged code on ALOHA sim insertion (ACT repo sim_env).

    collect.py TASK CODE_DIR N OUT.hdf5 --seed-start S [--workers W] [--action-noise SIGMA]
               [--perturb SPEC ...] [--perturb-share P] [--check [--seeds A,B,..] [--record K --record-out FILE]]
               [--max-attempts M]

TASK = insertion. CODE_DIR holds workflow/ (a GaP graph; skills/ beside it, if any, is searched before the task's
skill registries). The graph runs through sim_adapters/backends/aloha (env facade, connector, cameras, vision tool
filter and runtime guard). Interpreter: one with GaP and the ACT repo simulator; env: ALOHA_ACT_ROOT (the ACT repo).

Per control step: the command the graph sent (`actions`, float32, what a demonstration records), what was executed
(`executed_actions`, as on every benchmark; older files call it `executed`: the command + action noise /
hand push), the simulator state BEFORE the step (`states` = [time, qpos,
qvel]), the observation qpos/qvel (`obs/qpos`, `obs/qvel`), the GaP node running (`step_index` into attr
`step_names`, full node ids in first-run order) and `perturbed`. The graph is interrupted at its first successful
step (reward 4); the episode is then padded to the full 500 steps by holding the last command (step name
"hold (after success)"; ACT's loader needs equal-length episodes, and the official episodes are full length; attrs
`graph_steps`, `padded_steps`). Only successful episodes are written (--check: none; prints `K/A succeeded`).
Privileged code checks (--check): --seeds A,B,.. runs exactly those scenes (in that order); --record K keeps the first K
episodes and every failed one (the first 50 in seed order) in --record-out FILE (default OUT) as data/ep_<seed> (the
demo fields above plus attr success), for `fx video --check` (MuJoCo renders of `states`). Both print
`perturbed episodes completed P/Q` (robosuite_common/perturb.py episodes_line: Q = episodes a push / object move acted
in, P = those that succeeded; episodes drawn for a perturbation whose node never came are reported after it).
Images are not recorded here: `render_demos.py` replays the executed actions (and object pushes, attr `events`) in the
benchmark env on the GPU that trains/evaluates and writes the ACT-format episodes with the images the policy sees.

--action-noise SIGMA: executed = command + N(0, SIGMA) on the 12 arm joints (rad), each step.
--perturb STEP:hand_left|hand_right|hand:MM[:DIR[:STEPS]] (hand = hand_right, the peg's): when the graph first enters STEP (a node id, node name or
  subgraph name), push that hand MM mm (DIR side|up|down|any, default side) through a Cartesian offset on its commanded
  joints (gripper-link position Jacobian, damped least squares) over STEPS control steps (default 10), ramped in and
  out over 3 steps (robosuite_common/perturb.py: the same direction draw and ramp on every benchmark). --perturb STEP:object:MM[:DIR]: move the peg (STEP:peg:...) or socket (STEP:socket:...) or
  `object` (= peg) MM mm once when STEP starts. --perturb-share P: fraction of episodes perturbed (default 1).
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
HOLD = "hold (after success)"
NO_NODE = "(no node)"
DIRS = {"side": None, "up": (0, 0, 1), "down": (0, 0, -1), "any": None}
OBJ_JOINT = {"object": "red_peg_joint", "peg": "red_peg_joint", "socket": "blue_socket_joint"}


class Spec:
    def __init__(self, text: str):
        parts = text.split(":")
        if len(parts) < 3:
            raise SystemExit(f"--perturb {text!r}: STEP:hand_left|hand_right|object|peg|socket:MM[:DIR[:STEPS]]")
        self.text, self.step, self.what, self.mm = text, parts[0], parts[1], float(parts[2])
        if self.what == "hand":      # the contract's single-arm spelling: the right hand (it holds the peg)
            self.what = "hand_right"
        self.dir = parts[3] if len(parts) > 3 and parts[3] else "side"
        self.steps = int(parts[4]) if len(parts) > 4 and parts[4] else 10
        if self.what not in ("hand_left", "hand_right", *OBJ_JOINT) or self.dir not in DIRS:
            raise SystemExit(f"--perturb {text!r}: unknown target or direction")
        if not 0 < self.mm <= 100 or not 3 <= self.steps <= 200 or (self.what in OBJ_JOINT and len(parts) > 4):
            raise SystemExit(f"--perturb {text!r}: 0 < MM <= 100, 3 <= STEPS <= 200, no STEPS for object "
                             "(robosuite_common/perturb.py Spec)")

    def matches(self, node: str) -> bool:
        parts = node.split(".")
        return self.step in (node, parts[-1], parts[0])


def _shared():
    """benchmarks/robosuite_common/perturb.py (direction draw, ramp weights), loaded by path: the same on every benchmark."""
    import importlib.util
    if "shared_perturb" not in sys.modules:
        spec = importlib.util.spec_from_file_location("shared_perturb",
                                                      Path(__file__).resolve().parents[1] / "robosuite_common" / "perturb.py")
        m = importlib.util.module_from_spec(spec)
        sys.modules["shared_perturb"] = m
        spec.loader.exec_module(m)
    return sys.modules["shared_perturb"]


def _direction(rng, d: str) -> np.ndarray:
    return _shared().direction(d, rng)


class Perturber:
    """Action noise + pushes, applied between the graph's command and the simulator (an env action_filter)."""

    def __init__(self, specs, active: bool, rng, noise: float):
        self.specs, self.active, self.rng, self.noise = specs, active, rng, float(noise)
        self.fired: set[int] = set()
        self.pushes: list[dict] = []       # {arm, dx (3,), t0, steps}
        self.events: list[dict] = []       # object moves: {t, joint, dx}
        self.log: list[dict] = []
        self.perturbed_now = False

    def node_started(self, env, node: str) -> None:
        if not self.active:
            return
        for i, s in enumerate(self.specs):
            if i in self.fired or not s.matches(node):
                continue
            self.fired.add(i)
            dx = _direction(self.rng, s.dir) * s.mm / 1000.0
            t = env._sim_step_count
            if s.what in OBJ_JOINT:
                env.bus.call(_move_object, env, OBJ_JOINT[s.what], dx)
                self.events.append({"t": t, "joint": OBJ_JOINT[s.what], "dx": dx.tolist()})
            else:
                self.pushes.append({"arm": 0 if s.what == "hand_left" else 1, "dx": dx, "t0": t, "steps": s.steps})
            self.log.append({"spec": s.text, "node": node, "t": t, "dx_m": dx.round(5).tolist()})

    def __call__(self, env, action: np.ndarray) -> np.ndarray:
        a = np.asarray(action, np.float64).copy()
        t = env._sim_step_count
        self.perturbed_now = False
        for p in self.pushes:
            k, n = t - p["t0"], p["steps"]
            w = float(_shared()._weights(n)[k]) if 0 <= k < n else 0.0
            if w > 0:
                a += w * _hand_dq(env, p["arm"], p["dx"])
                self.perturbed_now = True
        if self.noise > 0:
            idx = np.r_[0:6, 7:13]
            a[idx] += self.rng.normal(0, self.noise, 12)
        return a.astype(np.float32)


def _move_object(env, joint: str, dx) -> None:
    import mujoco
    m, d = env.model, env.data
    j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, joint)
    qa, va = int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j])
    d.qpos[qa:qa + 3] += np.asarray(dx, float)
    d.qvel[va:va + 6] = 0.0
    mujoco.mj_forward(m, d)


def _hand_dq(env, arm: int, dx) -> np.ndarray:
    import mujoco
    m, d = env.model, env.data
    b = env.gripper_body[arm]
    jacp = np.zeros((3, m.nv))
    mujoco.mj_jacBody(m, d, jacp, None, b)
    dofs = env.arm_dofadr[arm]
    J = jacp[:, dofs]
    dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(3), np.asarray(dx, float))
    out = np.zeros(14)
    out[(0 if arm == 0 else 7):(0 if arm == 0 else 7) + 6] = dq
    return out


class _Tracker:
    def __init__(self):
        from gap.runtime import tracing
        self.running: list[str] = []
        self.listener = None
        cls = tracing.DagTrace
        start, end = cls.start_node, cls.end_node
        me = self

        def start_node(trace, name, *a, **k):
            me.running.append(name)
            if me.listener:
                me.listener(name)
            return start(trace, name, *a, **k)

        def end_node(trace, name, *a, **k):
            if name in me.running:
                me.running.reverse()
                me.running.remove(name)
                me.running.reverse()
            return end(trace, name, *a, **k)

        cls.start_node, cls.end_node = start_node, end_node

    def current(self) -> str:
        return self.running[-1] if self.running else NO_NODE


def _episode(task, program: Path, seed: int, skills, trace_root: Path, tracker, specs, share, noise):
    import gap
    from aloha_sim.env import EpisodeOver
    from sim_adapters.backends.aloha import runtime as rt

    rng = np.random.default_rng(seed)
    active = bool(specs) and rng.random() < share
    pert = Perturber(specs, active, rng, noise)
    horizon = int(task["evaluation"]["splits"]["development"]["horizon"])
    from sim_adapters import profiles
    profile = profiles.profile_name(task)
    env, connector, _info = rt.build_episode(task, seed, horizon)
    rt._filter_tools(connector, profile)
    if active or noise > 0:
        env.action_filter = pert
    q = lambda: (np.asarray(env.act.task.get_qpos(env.physics), np.float32),  # noqa: E731
                 np.asarray(env.act.task.get_qvel(env.physics), np.float32))
    rec = {"states": [env.get_state()], "qpos": [q()[0]], "qvel": [q()[1]], "step_index": [], "perturbed": []}
    names: list[str] = []

    def on_step(e, action):
        node = tracker.current()
        if node not in names:
            names.append(node)
        rec["step_index"].append(names.index(node))
        rec["perturbed"].append(bool(pert.perturbed_now) or any(ev["t"] == e._sim_step_count - 1 for ev in pert.events))
        rec["states"].append(np.concatenate([[e.data.time], e.data.qpos, e.data.qvel]).copy())
        qp, qv = q()
        rec["qpos"].append(qp)
        rec["qvel"].append(qv)

    env.add_step_observer(on_step)
    tracker.running.clear()
    tracker.listener = lambda name: pert.node_started(env, name)
    err = None
    skill_paths = ([str(program)] if (program / "skills").is_dir() else []) + list(skills)
    try:
        result = gap.execute(str(program / "workflow"), connector, skills=skill_paths or None,
                             trace_dir=trace_root / f"seed_{seed}", checkpoints="warn")
        if getattr(result, "error", None) is not None:
            err = f"{type(result.error).__name__}: {result.error}"
    except EpisodeOver as exc:
        err = None if env.task_completed() else str(exc)
    except Exception as exc:  # noqa: BLE001
        err = f"{type(exc).__name__}: {exc}"
    finally:
        tracker.listener = None
    graph_steps = env._sim_step_count
    ok = env.task_completed()
    tracker.running[:] = [HOLD]
    env.end_on_success = False
    while env._sim_step_count < horizon:
        env._step_once()
    T = len(env.actions)
    out = {"actions": np.asarray(env.actions, np.float32),
           "executed_actions": np.asarray(env.executed, np.float32),
           "states": np.asarray(rec["states"][:T]), "obs/qpos": np.asarray(rec["qpos"][:T]),
           "obs/qvel": np.asarray(rec["qvel"][:T]), "step_index": np.asarray(rec["step_index"][:T], np.int32),
           "perturbed": np.asarray(rec["perturbed"][:T], bool)}
    env.close()
    if HOLD not in names:
        names.append(HOLD)
    info = {"seed": seed, "success": bool(ok), "graph_steps": graph_steps, "padded_steps": T - graph_steps,
            # perturbed: a push or object move really acted (its node came); perturb_active: drawn for one
            "perturb_active": active, "perturbed": bool(active and out["perturbed"].any()),
            "error": None if ok else (err or "no success")[:300]}
    attrs = {"perturbations": json.dumps(pert.log), "events": json.dumps(pert.events)}
    return ok, out, names, info, attrs


def _worker(job):
    sys.path[:0] = [str(REPO), str(REPO / "sim_adapters" / "sims")]
    import logging
    logging.disable(logging.WARNING)
    from sim_adapters import profiles
    from sim_adapters.backends.aloha import runtime as rt
    from sim_adapters.spec import load_task_spec
    task = load_task_spec(Path(job["task_json"]))
    profiles.configure_task_profile(task, profiles.run_profile("vision"))   # the released programs: vision
    skills = [str(p) for p in profiles.skill_paths(task)]
    rt.install_guard(profiles.profile_name(task))
    tracker = _Tracker()
    specs = [Spec(s) for s in job["specs"]]
    rows = []
    import h5py
    with h5py.File(job["part"], "w") as f:
        g = f.create_group("data")
        for seed in job["seeds"]:
            t0 = time.time()
            ok, rec, names, info, attrs = _episode(task, Path(job["program"]), seed, skills, Path(job["trace_root"]),
                                                   tracker, specs, job["share"], job["noise"])
            info["wall_s"] = round(time.time() - t0, 1)
            rows.append(info)
            print(json.dumps(info), flush=True)
            recorded = job["check"] and job.get("record") and (not ok or seed in job["record"])
            if (not ok or job["check"]) and not recorded:
                continue
            d = g.create_group(f"seed_{seed}")
            for k, v in rec.items():
                d.create_dataset(k, data=v)
            d.attrs.update(seed=seed, step_names=json.dumps(names), graph_steps=info["graph_steps"],
                           padded_steps=info["padded_steps"], model_file="bimanual_viperx_insertion.xml",
                           num_samples=len(rec["actions"]), success=bool(ok), **attrs)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("task")
    p.add_argument("code_dir")
    p.add_argument("n", type=int)
    p.add_argument("out", nargs="?", default="")
    p.add_argument("--seed-start", type=int, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--action-noise", type=float, default=0.0)
    p.add_argument("--perturb", action="append", default=[])
    p.add_argument("--perturb-share", type=float, default=1.0)
    p.add_argument("--check", action="store_true")
    p.add_argument("--max-attempts", type=int, default=0)
    p.add_argument("--task-json", default="")
    p.add_argument("--seeds", default="", help="check: run exactly these scene seeds (A,B,..), in this order")
    p.add_argument("--record", type=int, default=0, help="check: keep the first K episodes and every failed one "
                   "(up to 50) in --record-out as data/ep_<seed>")
    p.add_argument("--record-out", default="")
    a = p.parse_args()
    if a.task != "insertion":
        raise SystemExit("aloha_act: only TASK=insertion")
    program = Path(a.code_dir).resolve()
    if not (program / "workflow" / "workflow.json").is_file():
        raise SystemExit(f"{program}: a privileged code folder holds workflow/workflow.json (a GaP graph)")
    [Spec(s) for s in a.perturb]
    task_json = a.task_json or str(REPO / "sim_adapters" / "tasks" / "aloha" / "act_insertion.json")
    attempts = a.max_attempts or (a.n if a.check else int(a.n * 1.25) + 4)
    seeds = list(range(a.seed_start, a.seed_start + attempts))
    if a.seeds:
        if not a.check:
            raise SystemExit("--seeds is for code checks (--check)")
        seeds = [int(x) for x in a.seeds.split(",") if x.strip()]
    if not 0 <= a.record <= 50:
        raise SystemExit("--record K: 0..50")
    rec_out = Path(a.record_out or (a.out or "")).resolve() if a.check and a.record else None
    out = Path(a.out or f"/tmp/aloha_check_{os.getpid()}.hdf5").resolve()
    parts = Path(str(out) + ".parts")
    parts.mkdir(parents=True, exist_ok=True)
    W = max(1, min(a.workers, len(seeds)))
    jobs = [{"task_json": task_json, "program": str(program), "seeds": seeds[w::W],
             "part": str(parts / f"p{w}.hdf5"), "trace_root": str(parts / "traces"), "check": a.check,
             "specs": a.perturb, "share": a.perturb_share, "noise": a.action_noise,
             "record": seeds[:a.record] if rec_out else []}
            for w in range(W)]
    t0 = time.time()
    with mp.get_context("spawn").Pool(W) as pool:
        rows = sorted((r for part in pool.map(_worker, jobs) for r in part), key=lambda r: r["seed"])
    import shutil
    shutil.rmtree(parts / "traces", ignore_errors=True)
    if a.out:
        Path(str(out) + ".episodes.json").write_text(json.dumps(rows, indent=0))
    ok_rows = [r for r in rows if r["success"]]
    pn = sum(r["perturbed"] for r in rows)
    pok = sum(r["perturbed"] and r["success"] for r in rows)
    missed = sum(r["perturb_active"] and not r["perturbed"] for r in rows)
    if a.check:
        if rec_out:   # the first K episodes and the failed ones (first 50 in seed order), for fx video --check / fetch check
            import h5py
            order = {s_: i for i, s_ in enumerate(seeds)}
            want = sorted(set(seeds[:a.record]) | set(sorted((r["seed"] for r in rows if not r["success"]),
                                                             key=order.get)[:50]), key=order.get)
            rec_out.parent.mkdir(parents=True, exist_ok=True)
            with h5py.File(rec_out, "w") as fo:
                g = fo.create_group("data")
                for seed in want:
                    for part in sorted(parts.glob("p*.hdf5")):
                        with h5py.File(part, "r") as fp:
                            if f"seed_{seed}" in fp["data"]:
                                fp.copy(fp["data"][f"seed_{seed}"], g, name=f"ep_{seed}")
                                break
                g.attrs.update(teacher=str(program), action_noise=a.action_noise, perturb=json.dumps(a.perturb),
                               perturb_share=a.perturb_share, recorded=json.dumps(want))
            print(f"recorded {len(want)} episodes in {rec_out} (data/ep_<seed>)")
        shutil.rmtree(parts, ignore_errors=True)
        print(f"{len(ok_rows)}/{len(rows)} succeeded ({(time.time() - t0) / 60:.1f} min); "
              + _shared().episodes_line(pok, pn, missed))
        for r in rows:
            if not r["success"]:
                print(f"  failed seed {r['seed']}: {r['graph_steps']} graph steps; {r['error']}")
        return
    import h5py
    keep = [r["seed"] for r in ok_rows][: a.n]
    total = 0
    with h5py.File(out, "w") as fo:
        g = fo.create_group("data")
        i = 0
        for seed in keep:
            for part in sorted(parts.glob("p*.hdf5")):
                with h5py.File(part, "r") as fp:
                    if f"seed_{seed}" in fp["data"]:
                        fp.copy(fp["data"][f"seed_{seed}"], g, name=f"demo_{i}")
                        total += int(fp["data"][f"seed_{seed}"].attrs["num_samples"])
                        i += 1
                        break
        g.attrs.update(seed=a.seed_start, attempts=len(rows), kept=i, num_samples=total, teacher=str(program),
                       teacher_kind="gap_graph_vision", task="sim_insertion_human", action_noise=a.action_noise,
                       perturb=json.dumps(a.perturb), perturb_share=a.perturb_share,
                       env_args=json.dumps({"env": "act sim_env sim_insertion_human", "version": "aloha-act-v1"}))
    shutil.rmtree(parts, ignore_errors=True)
    print(f"attempts {len(rows)} kept {i} -> {out} ({total} samples, {(time.time() - t0) / 60:.1f} min); "
          + _shared().episodes_line(pok, pn, missed))


if __name__ == "__main__":
    main()
