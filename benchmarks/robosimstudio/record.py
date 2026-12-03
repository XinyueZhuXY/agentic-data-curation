#!/usr/bin/env python
"""Run a GaP program on a RoboSimStudio task and record the policy's demonstrations (one worker, a list of seeds).

Runs under the RoboSimStudio interpreter with the repository on PYTHONPATH (collect.py starts it). Episodes are the
sim_adapters RoboSimStudio episodes (sim_adapters/backends/rss/runtime.py `run`: Episode, gap.execute, then up to 100
holding steps until the task's goal latches), with one extra step observer that records, at every 20 Hz control step
k (k = 0 is the reset state):
    <cam>_rgb [T,H,W,3] uint8       (common.policy_inputs: the env's own observation images, resized to common.hw)
    state     [T,14]  float32       [qL(6), gripL, qR(6), gripR] measured
    target    [T,14]  float32       the command applied during step k (k = 0: the held start pose)
    actions   [T,14]  float32       label of frame k = the command applied during step k+1 (last frame: its own)
    objects   [T,21]  float32       the task's three object world poses [x y z qx qy qz qw] (analysis only)
    success   [T]     bool          goal latched at step k
    executed  [T,14]  float32       the command sent to the simulator during step k (= target unless noised or pushed)
    perturbed [T]     bool          a hand push or object move acted during step k
Recording stops when the episode ends (success latched, program error, or horizon).

    python -m benchmarks.robosimstudio.record --graph WORKFLOW_DIR --seeds 1,2,3 --out OUT [--task TASK.json]
        [--skills a,b] [--horizon 3000] [--action-noise SIGMA] [--perturb SPEC ...] [--perturb-share P]
        [--step-objects JSON] [--no-images] [--zlib]

Noise and pushes (benchmarks/robosuite_common/perturb.py semantics on absolute joint targets, as
benchmarks/yamlab/collect.py):
  --action-noise SIGMA   execute clean + N(0, SIGMA^2) rad on the 12 arm joint targets of every control step (grippers
                         not noised; clipped to the joint limits). The recorded target / action stays the privileged code's
                         clean command (the following frames show the recovery).
  --perturb STEP:hand|hand_left|hand_right:MM[:DIR[:STEPS]]   when the graph first enters node STEP (node name or its
                         last / first dotted part), push that hand MM mm (DIR side|up|down|any, world frame; `hand` = the
                         arm that moved most over the last 10 steps) over STEPS steps (default 10): the joint offset of a
                         tool-centre displacement of MM mm (RoboSimStudio's IK, orientation held, re-solved at the clean
                         target of every step the privileged code moves the arm) ramps in over 3 steps, holds, and ramps out.
  --perturb STEP:object:MM[:DIR]   move the manipulated object (--step-objects[STEP], default the task's first object) MM mm once
                         (velocities zeroed) before the next step.
  --perturb-share P      share of episodes perturbed (default 1; drawn per scene from the seed).

Writes OUT/episodes/seed_<seed>.npz, OUT/episode_results.jsonl (the runtime's row + "recorded_frames"), and the GaP
traces and step evidence under OUT/traces, OUT/evidence.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmarks.robosimstudio import common as C  # noqa: E402
from benchmarks.robosuite_common import perturb as P  # noqa: E402

RAMP = 3


class JointPerturber:
    """One episode's execution noise and pushes on the 14-D absolute joint command (as benchmarks/yamlab/collect.py).
    execute() runs on the simulator's owner thread, inside env.step."""

    def __init__(self, specs, active, rng, noise, episode, default_object):
        self.specs, self.active, self.rng, self.noise = list(specs), bool(active), rng, float(noise)
        self.ep, self.default_object = episode, default_object
        self.fired, self.pending, self.running, self.log = set(), [], [], []
        self.hist: list[np.ndarray] = []
        self.last_executed = None
        self.last_pushed = False

    def step_started(self, name, aliases=(), object_name=None):
        if not self.active:
            return
        for i, s in enumerate(self.specs):
            if i not in self.fired and s.matches(name, aliases):
                self.fired.add(i)
                self.pending.append((s, object_name))

    def _arm_for(self, kind):
        if kind == "hand_left":
            return 0
        if kind == "hand_right":
            return 1
        if len(self.hist) < 2:
            return 1
        h = np.asarray(self.hist[-10:])
        return 0 if np.abs(np.diff(h[:, 0:6], axis=0)).sum() > np.abs(np.diff(h[:, 7:13], axis=0)).sum() else 1

    def joint_offset(self, arm: int, q6, dx) -> tuple[np.ndarray, str, np.ndarray]:
        """Joint offset that moves the arm's tool centre by dx (world) at joints q6, orientation held: RoboSimStudio's IK
        (the solver the graph's robot.* tools use), else damped least squares on the forward kinematics."""
        ik = self.ep.ik
        bench = self.ep.env.env
        armik = ik._arm(arm)
        coords = list(armik.arm_coords)
        template = np.asarray(bench.state.joint_q.numpy(), dtype=np.float64)
        q6 = np.asarray(q6, dtype=np.float64)

        def fk(q):
            full = template.copy()
            full[coords] = q
            p, quat = armik.fk_ee(full.astype(np.float32))
            return np.asarray(p, np.float64), np.asarray(quat, np.float64)

        p0, quat0 = fk(q6)
        goal = p0 + dx
        try:
            full = template.copy()
            full[coords] = q6
            q, err = ik._solve_rows(ik.solver_for(arm), q6.reshape(1, -1), goal, quat0, "held", full)
            q = np.asarray(q, np.float64).reshape(-1)[:6]
            if float(np.asarray(err)[0, 0]) < 0.002 and np.abs(q - q6).max() < 0.5:
                return q - q6, "ik", fk(q)[0] - p0
        except Exception:  # noqa: BLE001 - fall back to DLS below
            pass

        def rotvec(qa, qb):        # rotation from quat qa to qb (xyzw), as a rotation vector
            from scipy.spatial.transform import Rotation as R
            return (R.from_quat(qb) * R.from_quat(qa).inv()).as_rotvec()

        q = q6.copy()
        for _ in range(10):
            p, quat = fk(q)
            e = np.r_[goal - p, rotvec(quat, quat0)]
            if np.linalg.norm(e[:3]) < 2e-4:
                break
            J = np.zeros((6, 6))
            for j in range(6):
                d = np.zeros(6)
                d[j] = 1e-4
                pj, qj = fk(q + d)
                J[:, j] = np.r_[(pj - p) / 1e-4, rotvec(quat, qj) / 1e-4]
            q = q + J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e)
        return q - q6, "dls", fk(q)[0] - p0

    def move_object(self, name, dx) -> str | None:
        """Shift the free joint of the object's body by dx (velocities zeroed). Owner thread."""
        import newton
        bench = self.ep.env.env
        m = bench.model
        key = (name or self.default_object or "").lower().replace("_", "")
        if not key:
            return None
        labels, types = list(m.joint_label), m.joint_type.numpy()
        free = int(newton.JointType.FREE) if hasattr(newton, "JointType") else 4
        j = next((k for k, lab in enumerate(labels) if int(types[k]) == free
                  and key in lab.lower().replace("_", "")), None)
        if j is None:
            return None
        qs, ds = int(m.joint_q_start.numpy()[j]), int(m.joint_qd_start.numpy()[j])
        pl = bench.pipeline
        q, qd = pl.state_0.joint_q.numpy().copy(), pl.state_0.joint_qd.numpy().copy()
        q[qs:qs + 3] += np.asarray(dx, q.dtype)
        qd[ds:ds + 6] = 0.0
        for st in (pl.state_0, pl.state_1):          # both halves of the double buffer (as Sim.reset_scene)
            st.joint_q.assign(q)
            st.joint_qd.assign(qd)
            newton.eval_fk(m, st.joint_q, st.joint_qd, st)
        # the CPU MuJoCo solver steps its own mj_data (update_data_interval 0): write the moved state into it too
        solver = getattr(getattr(pl, "program", None), "mujoco_solver", None) or getattr(pl, "solver", None)
        if solver is not None and getattr(solver, "mj_data", None) is not None and hasattr(solver, "_update_mjc_data"):
            solver._update_mjc_data(solver.mj_data, m, pl.state_0)
        if hasattr(pl, "mark_dirty"):
            pl.mark_dirty()
        return labels[j].rsplit("/", 1)[-1]

    def execute(self, clean14, t):
        """(executed 14-D command, pushed) for the step about to run, from the privileged code's clean command."""
        direction = P.direction
        a = np.array(clean14, dtype=np.float64)
        moved = False
        for s, obj in self.pending:
            dx = direction(s.dir, self.rng) * s.mm / 1000.0
            entry = {"step_name": s.step, "kind": s.kind, "mm": s.mm, "dir": s.dir, "t": int(t),
                     "vector_mm": np.round(dx * 1000.0, 2).tolist()}
            if s.kind.startswith("hand"):
                arm = self._arm_for(s.kind)
                dq, how, got = self.joint_offset(arm, a[7 * arm:7 * arm + 6], dx)
                w = np.array([min(1.0, (k + 1) / RAMP, (s.steps - k) / RAMP) for k in range(s.steps)])
                self.running.append({"arm": arm, "dx": dx, "dq": dq, "q": a[7 * arm:7 * arm + 6].copy(), "w": w, "k": 0})
                entry.update(steps=s.steps, arm=("left", "right")[arm], dq=np.round(dq, 4).tolist(), solver=how,
                             tcp_mm=np.round(got * 1000.0, 2).tolist())
            else:
                entry["object"] = self.move_object(obj, dx)
                moved = entry["object"] is not None
            self.log.append(entry)
        self.pending = []
        pushed = bool(self.running) or moved
        for r in self.running:
            q6 = a[7 * r["arm"]:7 * r["arm"] + 6]
            if np.abs(q6 - r["q"]).max() > 1e-6:   # the privileged code moved the arm: the same joint offset is no longer the
                r["dq"] = self.joint_offset(r["arm"], q6, r["dx"])[0]   # same tool-centre displacement; re-solve it here
                r["q"] = q6.copy()
            a[7 * r["arm"]:7 * r["arm"] + 6] += r["w"][r["k"]] * r["dq"]
            r["k"] += 1
        self.running = [r for r in self.running if r["k"] < len(r["w"])]
        if self.noise > 0:
            a[0:6] += self.noise * self.rng.normal(size=6)
            a[7:13] += self.noise * self.rng.normal(size=6)
        env = self.ep.env
        for arm_id, arm in enumerate(env.arm_names):       # the arms' joint limits (as the graph's own commands)
            lim = np.array([env.joint_limits[f"{arm}_joint{i + 1}"] for i in range(6)])
            a[7 * arm_id:7 * arm_id + 6] = np.clip(a[7 * arm_id:7 * arm_id + 6], lim[:, 0], lim[:, 1])
        return a, pushed

    def attrs(self) -> str:
        return json.dumps(self.log)


def install_perturbation(episode, state: dict) -> None:
    """Route every joint-mode env.step of this worker through state["pert"] (when set): the executed arm targets
    become clean + push + noise; the facade's held targets (what the recorder reads as the privileged code's command) are not
    touched. Also marks GaP node entries for --perturb (gap.runtime.tracing.DagTrace.start_node)."""
    env = episode.env
    bench = env.env
    inner = bench.step
    mode_name = env.JOINT_MODE
    per_arm = bench.controllers[mode_name].per_arm
    slots = [env._slot(n) * per_arm for n in env.arm_names]

    def step(action=None, mode: str = "", **kw):
        pert = state.get("pert")
        if pert is None or action is None or mode != mode_name:
            state["executed"], state["pushed"] = None, False
            return inner(action, mode=mode, **kw)
        act = np.array(action, dtype=np.float32, copy=True)
        clean = np.zeros(14)
        for arm_id, b in enumerate(slots):
            clean[7 * arm_id:7 * arm_id + 6] = act[b:b + 6]
            clean[7 * arm_id + 6] = act[b + per_arm - 1]
        executed, pushed = pert.execute(clean, state.get("t", 0))
        pert.hist.append(clean)
        for arm_id, b in enumerate(slots):
            act[b:b + 6] = executed[7 * arm_id:7 * arm_id + 6].astype(np.float32)
        state["executed"], state["pushed"] = executed, pushed
        return inner(act, mode=mode, **kw)

    bench.step = step
    from gap.runtime import tracing
    start0 = tracing.DagTrace.start_node
    objects = state.get("step_objects") or {}

    def start_node(trace, name, *a, **k):
        pert = state.get("pert")
        if pert is not None:
            parts = str(name).split(".")
            aliases = tuple(dict.fromkeys([parts[-1], parts[0]] if len(parts) > 1 else []))
            obj = objects.get(name) or next((objects[x] for x in aliases if x in objects), None)
            pert.step_started(name, aliases, object_name=obj)
        return start0(trace, name, *a, **k)

    tracing.DagTrace.start_node = start_node



class Tape:
    def __init__(self, images: bool = True, pstate: dict | None = None, zlib: bool = False) -> None:
        self.images = images
        self.zlib = zlib
        self.pstate = pstate if pstate is not None else {}
        keys = (*C.IMAGE_KEYS,) if images else ()
        self.rows: dict[str, list] = {k: [] for k in (*keys, "state", "target", "executed", "perturbed", "tcp", "objects",
                                                      "success", "step")}

    def __call__(self, env) -> None:
        if self.images:
            obs = env._observation(refresh_cameras=True)     # owner thread: render directly (same as get_observation)
            images, state = C.policy_inputs(obs)
            for cam in C.CAMERAS:
                self.rows[f"{cam}_rgb"].append(images[cam])
        else:
            obs = env._observation(refresh_cameras=False)
            state = C.proprio(obs)
        self.rows["state"].append(state)
        target = []
        for arm_id in range(2):
            target += [float(v) for v in env.held_target(arm_id)]
            target.append(float(env._gripper_fraction.get(arm_id, 1.0)))
        self.rows["target"].append(np.asarray(target, np.float32))
        ex = np.asarray(target, np.float32)          # grippers: never noised, in the target's convention (1 open)
        if self.pstate.get("executed") is not None:
            ex[0:6], ex[7:13] = self.pstate["executed"][0:6], self.pstate["executed"][7:13]
        self.rows["executed"].append(ex)
        self.rows["tcp"].append(np.concatenate([np.asarray(obs.get(f"robot_cartesian_pos_{i}", np.zeros(3)), np.float32)[:3]
                                                for i in range(2)]))
        self.rows["perturbed"].append(bool(self.pstate.get("pushed", False)))
        self.pstate["executed"], self.pstate["pushed"] = None, False
        self.pstate["t"] = len(self.rows["state"])
        objs = env.last_obs.get("objects") or {}
        self.rows["objects"].append(np.concatenate([np.asarray(objs.get(n, np.zeros(7)), np.float32)[:7] for n in C.OBJECTS]))
        self.rows["success"].append(bool(env.last_info.get("success", False)))
        self.rows["step"].append(int(env._sim_step_count))

    def save(self, path: Path, seed: int) -> int:
        n = len(self.rows["state"])
        if n == 0:
            return 0
        if self.zlib:
            # images as one zlib (level 1) stream per frame = exactly the HDF5 gzip chunk build_demos writes (about half
            # the raw size on disk while the collection runs)
            import zlib

            out = {}
            for k, v in self.rows.items():
                if k.endswith("_rgb"):
                    arr = np.empty(len(v), dtype=object)
                    arr[:] = [zlib.compress(np.ascontiguousarray(f).tobytes(), 1) for f in v]
                    out[k] = arr
                else:
                    out[k] = np.asarray(v)
            out["images_zlib"] = np.bool_(True)
        else:
            out = {k: np.stack(v) if k.endswith("_rgb") else np.asarray(v) for k, v in self.rows.items()}
        tgt = out["target"]
        out["actions"] = np.concatenate([tgt[1:], tgt[-1:]], axis=0).astype(np.float32)
        ex, pb = out["executed"], out["perturbed"]   # aligned with actions: what step k+1 executed
        out["executed_actions"] = np.concatenate([ex[1:], ex[-1:]], axis=0).astype(np.float32)
        out["perturbed_actions"] = np.concatenate([pb[1:], pb[-1:]], axis=0).astype(bool)
        out["perturbations"] = np.array(self.pstate.get("log", "[]"))
        out["seed"] = np.int64(seed)
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, **out)
        os.replace(tmp, path)
        return n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", default=None, help="task name or task file (default: the selected task)")
    ap.add_argument("--graph", required=True, type=Path)
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--skills", default="")
    ap.add_argument("--horizon", type=int, default=C.COLLECT_HORIZON)
    ap.add_argument("--no-images", action="store_true", help="record low-dim data only (code checks)")
    ap.add_argument("--action-noise", type=float, default=0.0)
    ap.add_argument("--perturb", action="append", default=[])
    ap.add_argument("--perturb-share", type=float, default=1.0)
    ap.add_argument("--step-objects", default="{}", help="JSON {node: object} for STEP:object perturbations")
    ap.add_argument("--zlib", action="store_true", help="store frames as zlib streams (read by build_demos.py)")
    a = ap.parse_args()
    a.task = str(C.task_file(C.select(a.task or C.TASK)))
    specs = [P.Spec.parse(x) for x in a.perturb]
    recovery = bool(specs) or a.action_noise > 0
    import gap
    from sim_adapters.backends.rss import runtime as rt
    from sim_adapters.backends.rss.episode import HorizonExhausted

    task = rt._load_task(a.task)
    skills = [s for s in a.skills.split(",") if s]
    seeds = [int(s) for s in a.seeds.split(",") if s.strip()]
    graph = a.graph.resolve()
    rt.install_guard(C.PROFILE)   # vision, or hybrid (the cameras and the read-only sim.* tools)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "episodes").mkdir(exist_ok=True)
    rows_path = a.out / "episode_results.jsonl"
    done = set()
    if rows_path.exists():
        done = {json.loads(l)["seed"] for l in rows_path.read_text().splitlines() if l.strip()}
    episode = rt.Episode(task, a.horizon, profile=C.PROFILE, skills=skills)
    pstate: dict = {"step_objects": json.loads(a.step_objects or "{}")}
    if recovery:
        install_perturbation(episode, pstate)
    for seed in seeds:
        if seed in done:
            continue
        t0 = time.time()
        row = {"episode_id": seed, "seed": seed}
        recorder = tape = None
        rng = np.random.default_rng(int(seed))
        active = bool(specs) and rng.random() < float(a.perturb_share)
        pert = None
        try:
            env = episode.env
            pstate.update(pert=None, executed=None, pushed=False, t=0, log="[]")
            env.clean_rgb = os.environ.get("RSS_CLEAN_RGB", "1") == "1"   # the program perceives clean frames; the
            info = episode.reset(seed)                                       # recorder keeps the policy frames
            recorder = rt._recorder(env, a.out, seed, seed, {})
            tape = Tape(images=not a.no_images, pstate=pstate, zlib=a.zlib)
            if recovery:
                pert = JointPerturber(specs, active, rng, a.action_noise, episode, C.OBJECTS[0])
                pstate["pert"] = pert
            env.bus.call(tape, env)
            env.add_step_observer(tape)
            trace = a.out / "traces" / str(seed)
            graph_error, close = None, "graph finished"
            try:
                result = gap.execute(str(graph), episode.connector, skills=skills or None, trace_dir=trace,
                                     checkpoints="warn")
                if getattr(result, "error", None) is not None:
                    graph_error = f"{type(result.error).__name__}: {result.error}"
                row["graph_exit_status"] = getattr(result, "exit_status", None)
            except Exception as exc:  # noqa: BLE001
                graph_error = f"{type(exc).__name__}: {exc}"
            if graph_error and "horizon exhausted" in graph_error:
                close = "horizon"
            for _ in range(rt.POST_GRAPH_STEPS):
                if env.task_completed():
                    break
                try:
                    env._step_once()
                except HorizonExhausted:
                    close = "horizon"
                    break
            row.update(success=env.task_completed(), episode_length=env._sim_step_count, graph_error=graph_error,
                       termination_reason=close, metrics=rt._metrics(env, info))
        except Exception as exc:  # noqa: BLE001
            row.update(success=False, episode_length=0, termination_reason="runner_error",
                       graph_error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc()[-2000:])
        finally:
            pstate["pert"] = None
            if pert is not None:
                pstate["log"] = pert.attrs()
                row.update(perturb_active=bool(active), perturbed=bool(active and pert.log),
                           perturbations=json.loads(pert.attrs()))
            if recorder is not None:
                recorder.close()
            if tape is not None:
                if tape in episode.env._step_observers:
                    episode.env._step_observers.remove(tape)
                row["recorded_frames"] = tape.save(a.out / "episodes" / f"seed_{seed}.npz", seed)
        row["wall_s"] = round(time.time() - t0, 2)
        with rows_path.open("a") as fh:
            fh.write(json.dumps(row, default=float) + "\n")
        print(f"seed {seed} success={row.get('success')} len={row.get('episode_length')} "
              f"frames={row.get('recorded_frames')} {row['wall_s']}s", flush=True)
    episode.close()


if __name__ == "__main__":
    main()
