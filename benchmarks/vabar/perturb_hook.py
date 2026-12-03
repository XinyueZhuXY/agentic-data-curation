"""Noise and pushes for VABAR privileged code: execution noise and pushes on the fleet's joint targets (collect.py
--action-noise / --perturb / --perturb-share). Installed in every process of a `vabar run` by perturb_site/sitecustomize.py
when VABAR_PERTURB_CFG is set (collect.py sets it only when one of those flags is given; otherwise nothing here is
imported).

Semantics = benchmarks/yamlab/collect.py (robosuite_common/perturb.py Spec / direction), on the 14-D joint-position
command [arm0 q(6), grip0, arm1 q(6), grip1] (arms in the embodiment's declaration order = the order RoboSimStudio's
FleetRecorder writes `action` in):
  * noise: executed arm targets = clean + N(0, SIGMA^2) rad on the 12 arm joints at every 60 Hz control step (grippers
    never touched), clipped to the joint limits;
  * hand push: when world w's graph first enters node STEP (DagTrace.start_node; name or its last / first dotted part),
    the joint offset that moves that arm's tool centre MM mm (orientation held; damped least squares on the twin's own
    batched forward kinematics, FleetArmFK, at the clean target) is added over STEPS steps, ramped in/out over 3;
  * object push: the manipulated object's free joint moves MM mm once, velocities zeroed (FleetEnv._write_object).
  * per episode: rng = np.random.default_rng(episode_id); active = specs and rng.random() < share; pushes' directions and
    the noise are drawn from the same rng (as the other benchmarks).

Where: FleetEnv.step = control stage (the graph's trajectories / servo / grippers write joint_target_q on the device)
-> HERE: read the clean targets, write clean + offset -> physics step -> HERE: write the clean targets back. So the
snapshot the recorder takes after the step (steps.npz `action`, capture.npz `joint_target_q`) holds the privileged code's clean
command, nothing accumulates in a world whose targets nobody rewrites, and the executed command is kept beside the tape:
<run>/<episode:04d>/perturb_executed.npz (step [n], clean_arm / executed_arm [n, 12], perturbed [n], perturbations
json, active, action_noise) plus one row per episode in <run>/perturb_rows.jsonl.
"""

from __future__ import annotations

import importlib.abc
import importlib.machinery
import json
import os
import sys
import threading
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RAMP = 3
_LOCK = threading.RLock()


def perturb_module():
    """benchmarks/robosuite_common/perturb.py (Spec, direction) loaded by path: the parser every benchmark uses."""
    import importlib.util
    if "vabar_perturb_spec" in sys.modules:
        return sys.modules["vabar_perturb_spec"]
    for f in (HERE.parent / "robosuite_common" / "perturb.py", HERE / "perturb.py"):
        if f.is_file():
            spec = importlib.util.spec_from_file_location("vabar_perturb_spec", f)
            m = importlib.util.module_from_spec(spec)
            sys.modules["vabar_perturb_spec"] = m
            spec.loader.exec_module(m)
            return m
    raise RuntimeError("benchmarks/robosuite_common/perturb.py not found")


def _qmul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz])


def _rotvec(qa, qb):
    """Rotation taking quaternion qa to qb (xyzw), as a rotation vector."""
    qa = np.asarray(qa, float)
    q = _qmul(np.asarray(qb, float), np.array([-qa[0], -qa[1], -qa[2], qa[3]]))
    if q[3] < 0:
        q = -q
    s = np.linalg.norm(q[:3])
    if s < 1e-12:
        return 2.0 * q[:3]
    return 2.0 * np.arctan2(s, q[3]) * q[:3] / s


class Perturber:
    """One episode (one world) of noise and pushes on the 14-D joint command."""

    def __init__(self, hooks, world: int, episode: int, specs, share: float, noise: float):
        self.h, self.world, self.episode = hooks, int(world), int(episode)
        self.rng = np.random.default_rng(int(episode))
        self.specs, self.noise = list(specs), float(noise)
        self.active = bool(self.specs) and self.rng.random() < float(share)
        self.fired, self.pending, self.running, self.log = set(), [], [], []
        self.hist: list[np.ndarray] = []
        self.rows = {"step": [], "clean_arm": [], "executed_arm": [], "perturbed": []}
        self.closed = False

    def step_started(self, name, aliases=()):
        if not self.active:
            return
        with _LOCK:
            for i, s in enumerate(self.specs):
                if i not in self.fired and s.matches(name, aliases):
                    self.fired.add(i)
                    self.pending.append((s, str(name)))

    def _arm_for(self, kind):
        n = self.h.num_arms
        if n == 1:
            return 0
        if kind in ("hand_left", "hand_right"):
            want = kind.split("_")[1]
            for i, name in enumerate(self.h.arm_names):
                if want in name.lower():
                    return i
            return 0 if want == "left" else 1
        if len(self.hist) < 2:
            return 1
        h = np.asarray(self.hist[-10:])
        return 0 if np.abs(np.diff(h[:, 0:6], axis=0)).sum() > np.abs(np.diff(h[:, 7:13], axis=0)).sum() else 1

    def execute(self, fleet, clean14, t):
        """(executed 14-D command, pushed) for control step t, from the privileged code's clean command."""
        direction = perturb_module().direction
        a = np.array(clean14, dtype=np.float64)
        moved = False
        with _LOCK:
            pending, self.pending = self.pending, []
        for s, node in pending:
            dx = direction(s.dir, self.rng) * s.mm / 1000.0
            entry = {"step_name": s.step, "node": node, "kind": s.kind, "mm": s.mm, "dir": s.dir, "t": int(t),
                     "frame": int(t) // 6, "vector_mm": np.round(dx * 1000.0, 2).tolist()}
            if s.kind.startswith("hand"):
                arm = self._arm_for(s.kind)
                dq, how, got = self.h.joint_offset(fleet, self.world, arm, a[7 * arm:7 * arm + 6], dx)
                w = np.array([min(1.0, (k + 1) / RAMP, (s.steps - k) / RAMP) for k in range(s.steps)])
                self.running.append({"arm": arm, "dq": dq, "w": w, "k": 0})
                entry.update(steps=s.steps, arm=self.h.arm_names[arm], dq=np.round(dq, 4).tolist(), solver=how,
                             tcp_mm=np.round(got * 1000.0, 2).tolist())
            else:
                entry["object"] = self.h.move_object(fleet, self.world, dx)
                moved = entry["object"] is not None
            self.log.append(entry)
            print(f"[perturb_hook] episode {self.episode} world {self.world}: {json.dumps(entry)}", flush=True)
        pushed = bool(self.running) or moved
        for r in self.running:
            a[7 * r["arm"]:7 * r["arm"] + 6] += r["w"][r["k"]] * r["dq"]
            r["k"] += 1
        self.running = [r for r in self.running if r["k"] < len(r["w"])]
        if self.noise > 0:
            a[0:6] += self.noise * self.rng.normal(size=6)
            a[7:13] += self.noise * self.rng.normal(size=6)
        for arm in range(self.h.num_arms):
            lo, hi = self.h.limits[arm]
            a[7 * arm:7 * arm + 6] = np.clip(a[7 * arm:7 * arm + 6], lo, hi)
        return a, pushed

    def attrs(self) -> str:
        return json.dumps(self.log)


class Hooks:
    def __init__(self, cfg: dict):
        Spec = perturb_module().Spec
        self.specs = [Spec.parse(x) for x in cfg.get("perturb", [])]
        self.noise = float(cfg.get("action_noise", 0.0))
        self.share = float(cfg.get("perturb_share", 1.0))
        self.out = Path(cfg["out"]) if cfg.get("out") else None
        self.object = str(cfg.get("object") or "scissors")
        self.worlds: dict[int, Perturber] = {}
        self.by_episode: dict[int, Perturber] = {}
        self.layout = None
        self._fk = {}

    # ---------------------------------------------------------------- layout (once per fleet)
    def bind(self, fleet):
        if self.layout is fleet:
            return
        emb = fleet.scene.embodiment
        self.arm_names = [str(n) for n in emb.arms]
        self.arm_index = [emb.arms[n] for n in emb.arms]
        self.num_arms = len(self.arm_names)
        if self.num_arms not in (1, 2) or any(len(ix.arm_coords) != 6 for ix in self.arm_index):
            raise RuntimeError(f"perturb_hook: expected 1-2 arms of 6 joints, got "
                               f"{[(n, len(ix.arm_coords)) for n, ix in zip(self.arm_names, self.arm_index)]}")
        lo_all = np.asarray(fleet.model.joint_limit_lower.numpy(), dtype=np.float64)
        hi_all = np.asarray(fleet.model.joint_limit_upper.numpy(), dtype=np.float64)
        self.limits = []
        for ix in self.arm_index:
            dofs = [fleet.worlds.dof(int(d), 0) for d in ix.arm_dofs]
            self.limits.append((lo_all[dofs], hi_all[dofs]))
        self._fk = {}
        self.layout = fleet

    def _fk_for(self, fleet, arm):
        if arm not in self._fk:
            from robosimstudio.solvers.ik.fleet_fk import FleetArmFK
            handle = fleet.handles.arms[self.arm_names[arm]]
            self._fk[arm] = FleetArmFK(fleet.model, fleet.worlds, arm_coords=handle.arm_coords, ee_body=handle.ee_body,
                                       ee_offset=handle.ee_offset, ee_offset_rot=handle.ee_offset_rot)
        return self._fk[arm]

    def joint_offset(self, fleet, world, arm, q6, dx):
        """Joint offset moving this arm's tool centre by dx (world frame) at joints q6, orientation held: damped
        least squares on the twin's forward kinematics (FleetArmFK over the fleet's own model). Returns
        (dq, solver, achieved tool-centre displacement [m] by that FK)."""
        fk = self._fk_for(fleet, arm)
        fk.seed_from(fleet.host_joint_q())
        rows = fk.live_arm_coords()

        def pose(q):
            rows[world] = q
            p, quat = fk.poses(rows)
            return p[world].copy(), quat[world].copy()

        from robosimstudio.core.streams import reading
        with reading():
            q6 = np.asarray(q6, np.float64)
            p0, quat0 = pose(q6)
            goal = p0 + dx
            q = q6.copy()
            lo, hi = self.limits[arm]
            for _ in range(15):
                p, quat = pose(q)
                e = np.r_[goal - p, _rotvec(quat, quat0)]
                if np.linalg.norm(e[:3]) < 2e-4 and np.linalg.norm(e[3:]) < 2e-3:
                    break
                J = np.zeros((6, 6))
                for j in range(6):
                    d = np.zeros(6)
                    d[j] = 1e-4
                    pj, qj = pose(q + d)
                    J[:, j] = np.r_[(pj - p) / 1e-4, _rotvec(quat, qj) / 1e-4]
                q = np.clip(q + J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e), lo, hi)
            got = pose(q)[0] - p0
        return q - q6, "dls_fk", got

    def move_object(self, fleet, world, dx):
        """Shift world's manipulated object (its free joint) by dx, at rest. Returns the object's name."""
        names = [n for n in fleet.scene.objects if n not in set(fleet.parked(world))]
        key = self.object.lower()
        pick = next((n for n in names if key in n.lower()), None) or (names[0] if names else None)
        if pick is None:
            return None
        entity = fleet.scene.objects[pick]
        start = int(getattr(entity, "coord_start", -1))
        if start < 0:
            return None
        from robosimstudio.core.streams import reading
        with reading():
            q = np.asarray(fleet.pipeline.state_0.joint_q.numpy(), dtype=np.float64)
        c = fleet.worlds.coord(start, int(world))
        pose = q[c:c + 7].copy()
        pose[:3] += np.asarray(dx, np.float64)
        fleet._write_object(int(world), pick, pose)
        return pick

    # ---------------------------------------------------------------- lifecycle
    def reset_wave(self, fleet, episodes):
        self.bind(fleet)
        with _LOCK:
            self.worlds, self.by_episode = {}, {}
            for w, ep in enumerate(episodes):
                if ep is None:
                    continue
                p = Perturber(self, w, int(ep.episode_id), self.specs, self.share, self.noise)
                self.worlds[w] = p
                self.by_episode[p.episode] = p

    def node_started(self, trace, name):
        try:
            ep = int(Path(str(trace._output_dir)).name)
        except (AttributeError, ValueError):
            ep = None
        p = self.by_episode.get(ep) if ep is not None else None
        if p is None:   # fallback: the graph thread's name (gap-graph-w<world>)
            tn = threading.current_thread().name
            if tn.startswith("gap-graph-w"):
                p = self.worlds.get(int(tn[len("gap-graph-w"):]))
        if p is None or p.closed:
            return
        parts = str(name).split(".")
        p.step_started(name, tuple(dict.fromkeys([parts[-1], parts[0]] if len(parts) > 1 else [])))

    def before_physics(self, fleet):
        """Between the control stage and the physics step: write clean + offset. Returns the clean array or None."""
        live = [p for p in self.worlds.values() if not p.closed]
        if not live:
            return None
        from robosimstudio.core.streams import reading
        targets = fleet.pipeline.control.joint_target_q
        if targets is None:
            return None
        with reading():
            clean = np.asarray(targets.numpy()).copy()
        executed = clean.copy()
        t = int(fleet.step_count) + 1          # the snapshot after this step carries step_count + 1
        for p in live:
            idx = [[fleet.worlds.coord(int(c), p.world) for c in ix.arm_coords] for ix in self.arm_index]
            c14 = np.zeros(14)
            for arm, rows in enumerate(idx):
                c14[7 * arm:7 * arm + 6] = clean[rows]
            ex14, pushed = p.execute(fleet, c14, t)
            p.hist.append(c14)
            if len(p.hist) > 12:
                del p.hist[0]
            for arm, rows in enumerate(idx):
                executed[rows] = ex14[7 * arm:7 * arm + 6]
            p.rows["step"].append(t)
            p.rows["clean_arm"].append(np.r_[c14[0:6], c14[7:13]].astype(np.float32))
            p.rows["executed_arm"].append(np.r_[ex14[0:6], ex14[7:13]].astype(np.float32))
            p.rows["perturbed"].append(bool(pushed))
        with reading():
            targets.assign(executed.astype(clean.dtype))
        return clean

    def after_physics(self, fleet, clean):
        if clean is None:
            return
        from robosimstudio.core.streams import reading
        with reading():
            fleet.pipeline.control.joint_target_q.assign(clean)

    def finish_world(self, recorder, world):
        p = self.worlds.get(int(world))
        if p is None or p.closed:
            return
        d = recorder._dirs[int(world)] if 0 <= int(world) < len(recorder._dirs) else None
        if d is not None:
            r = p.rows
            np.savez_compressed(Path(d) / "perturb_executed.npz", step=np.asarray(r["step"], np.int64),
                                clean_arm=np.asarray(r["clean_arm"], np.float32).reshape(-1, 12),
                                executed_arm=np.asarray(r["executed_arm"], np.float32).reshape(-1, 12),
                                perturbed=np.asarray(r["perturbed"], bool), perturbations=np.array(p.attrs()),
                                active=np.bool_(p.active), action_noise=np.float64(p.noise),
                                episode=np.int64(p.episode))

    def close_slot(self, slot):
        p = self.worlds.get(int(slot.world))
        if p is None or p.closed or p.episode != int(slot.episode.episode_id):
            return
        p.closed = True
        if self.out is not None:
            row = {"episode_id": p.episode, "success": bool(slot.success), "perturb_active": bool(p.active),
                   "perturbed": bool(p.active and p.log), "perturbations": p.log, "action_noise": p.noise,
                   "steps": len(p.rows["step"])}
            self.out.mkdir(parents=True, exist_ok=True)
            with _LOCK, (self.out / "perturb_rows.jsonl").open("a") as fh:
                fh.write(json.dumps(row, default=float) + "\n")


# ---------------------------------------------------------------- patches
def _patch_fleet_env(module, hooks):
    cls = module.FleetEnv
    step0, reset0 = cls.step, cls.reset_wave
    wp = module.wp

    def step(self):
        if not hooks.worlds:
            return step0(self)
        if self._turn is None:
            self._control_stage()
            clean = hooks.before_physics(self)
            self.pipeline.step()
            hooks.after_physics(self, clean)
        else:
            with self._turn.stepping():
                self._control_stage()
                clean = hooks.before_physics(self)
                self.pipeline.step()
                hooks.after_physics(self, clean)
                wp.synchronize_device(self.model.device)
        self.step_count += 1

    def reset_wave(self, episodes, documents=None):
        out = reset0(self, episodes, documents)
        hooks.reset_wave(self, episodes)
        return out

    cls.step, cls.reset_wave = step, reset_wave


def _patch_recorder(module, hooks):
    cls = module.FleetRecorder
    finish0 = cls.finish_world

    def finish_world(self, world, slot, *, extra=None):
        if self.enabled:
            try:
                hooks.finish_world(self, world)
            except Exception as exc:  # noqa: BLE001
                print(f"[perturb_hook] could not write perturb_executed.npz for world {world}: {exc}", flush=True)
        return finish0(self, world, slot, extra=extra)

    cls.finish_world = finish_world


def _patch_runner(module, hooks):
    cls = module.RunnerFleet
    close0 = cls._close_slot

    def _close_slot(self, slot, fleet, policy, index):
        try:
            hooks.close_slot(slot)
        except Exception as exc:  # noqa: BLE001
            print(f"[perturb_hook] row for world {slot.world}: {exc}", flush=True)
        return close0(self, slot, fleet, policy, index)

    cls._close_slot = _close_slot


def _patch_tracing(module, hooks):
    cls = module.DagTrace
    start0 = cls.start_node

    def start_node(self, name, *a, **k):
        try:
            hooks.node_started(self, name)
        except Exception as exc:  # noqa: BLE001
            print(f"[perturb_hook] node hook: {exc}", flush=True)
        return start0(self, name, *a, **k)

    cls.start_node = start_node


def install(cfg: dict) -> None:
    hooks = Hooks(cfg)
    patches = {"robosimstudio_bench.envs.fleet": _patch_fleet_env, "robosimstudio.record.fleet": _patch_recorder,
               "robosimstudio_bench.run.fleet": _patch_runner, "gap.runtime.tracing": _patch_tracing}

    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name not in patches:
                return None
            spec = importlib.machinery.PathFinder.find_spec(name, path)
            if spec is None or spec.loader is None:
                return spec
            execute = spec.loader.exec_module

            def exec_module(module):
                execute(module)
                patches[name](module, hooks)

            spec.loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, Finder())
