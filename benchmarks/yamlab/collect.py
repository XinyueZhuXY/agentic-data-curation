#!/usr/bin/env python
"""Collect demos from GaP privileged code on SimScale PutPotOnCooktop.

    python -m benchmarks.yamlab.collect TASK PROGRAM_DIR N OUT.hdf5 --seed-start S [--workers W]
        [--action-noise SIGMA] [--perturb SPEC ...] [--perturb-share P] [--check [--record K [--record-out FILE]]]
        [--max-attempts M] [--seeds a,b,...] [--profile vision|privileged] [--like REF_LEROBOT_DIR]

TASK = put_pot_on_cooktop. PROGRAM_DIR holds workflow/ (workflow.json, scripts/) and optionally skills/. Run under
SimScale's Isaac Sim interpreter with GaP installed; W Isaac Sim processes share the visible GPU. The graph runs
through sim_adapters/backends/yamlab: Episode = the evaluation
env (yam_env.make_env, num_envs 1, GPU PhysX, pot_033 + cooktop_033, grasp clamp on), the connector's robot.* tools,
the three 320x240 cameras with depth and calibration, proprioception; the read-only sim.* tools are hidden under the
vision profile. Scene = yam_env.scene_draws(seed) for seed = S, S+1, ... An episode ends when the env terminates
(success: pick latched, then place held 30 frames with both grippers released; or an object off the table) or at
5400 frames. Attempts go on until N episodes succeed or M attempts are spent (default 1.5 N + 16); only successful
episodes are kept, the first N by seed.

Recording follows SimScale's own LeRobot recorder: frame t = the observation returned by env.step of action t, with
action t; every frame is kept as executed.
OUT = demo.hdf5 without images, per demo (30 Hz): actions [T,14] (clean absolute joint targets [left arm 6, left
finger, right arm 6, right finger], fingers -0.0475 open .. 0 closed), obs/state [T,14], executed_actions [T,14],
states [T,30] (pot pose, cooktop pose (position, quaternion wxyz), left arm 6 + 2 finger joints, right arm 6 + 2),
final_state [30], step_index [T] into attr step_names (the GaP node running), perturbed [T], attrs seed,
num_samples, perturbations (json). The camera frames (top / left / right, 240x320 RGB) are streamed into OUT's
folder `lerobot/` (a LeRobot v3 dataset, stream_to_lerobot.py under LEROBOT_PYTHON); this is what the policy trains on.
Checks (--check): --seeds runs exactly those scenes; --record K writes the failed episodes (the first 50 in seed order)
and the first K to --record-out FILE (default OUT) as data/ep_<seed> (the fields above plus JPEG camera frames
obs/top, obs/left, obs/right and attr success).

--check: run N episodes (--seeds: exactly those scenes, in that order), keep nothing, print `K/A succeeded`; with
--record K the failed episodes (the first 50 in seed order) and the first K are written to FILE (default OUT) as
data/ep_<seed>: actions (the privileged code's commands), executed_actions, states, perturbed, step_index, attrs seed, success,
step_names, perturbations, and the policy's frames obs/top, obs/left, obs/right (JPEG bytes; `fx video --check`).
Collect prints `attempts A kept K`.

Recovery demos (benchmarks/robosuite_common/perturb.py semantics on absolute joint targets):
  --action-noise SIGMA    execute clean + N(0, SIGMA^2) rad on the 12 arm joint targets of every frame (fingers not
                          noised; the privileged code moves a joint by <= 0.03-0.08 rad per frame).
  --perturb STEP:hand|hand_left|hand_right:MM[:DIR[:STEPS]]   when the graph first enters node STEP, push that hand
                          MM mm (DIR side|up|down|any, world frame; `hand` = the arm that moved most over the last 10
                          frames) over STEPS frames: the joint offset of a tool-point displacement of MM mm (YAM IK at
                          the clean target) ramps in over 3 frames, holds, and ramps out by the end. The push is not the
                          program's: its tools keep planning and holding from its own targets (without the push), as
                          with a real push.
  --perturb STEP:object:MM[:DIR]   move the pot MM mm once (PROGRAM_DIR/gap_program.json "step_objects" may name
                          pot or cooktop).
  --perturb-share P       share of episodes perturbed (default 1; drawn per scene from the seed).
Both always print `perturbed episodes completed P/Q` (0/0 without --perturb): Q = episodes in which a push or object
move acted, P = those that succeeded; episodes drawn for a perturbation whose step never came are reported after it.
--profile: graph profile; the initial privileged code was authored under `vision`, later code versions ran under
`privileged` (read-only sim.* tools available). Working files: OUT's folder /_work.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
TASKS = {"put_pot_on_cooktop": "PutPotOnCooktop-v0"}
# reserved scenes: privileged-code development (160,000,000-160,299,999), held-out scenes and spares (160,900,000+)
RESERVED = [(160_000_000, 160_300_000), (160_900_000, 161_000_000)]
INSTRUCTION = "Put the pot on the cooktop"            # SimScale's LeRobot task string
STATE_TEXT = ("pot pose, cooktop pose (pos xyz + quat wxyz, world) x 2, left arm 6, left fingers 2, right arm 6, "
              "right fingers 2")
NO_NODE = "(no node)"
LEROBOT_PY = os.environ.get("LEROBOT_PYTHON", sys.executable)
RAMP = 3


class _EpisodeOver(BaseException):
    """Raised into the graph thread once the episode has ended (BaseException: graph scripts' `except Exception`
    must not swallow it)."""


def perturb_module():
    """benchmarks/robosuite_common/perturb.py loaded by path (Isaac envs may ship their own top-level `benchmarks`)."""
    import importlib.util
    if "_collect_perturb" in sys.modules:
        return sys.modules["_collect_perturb"]
    spec = importlib.util.spec_from_file_location("_collect_perturb", REPO / "benchmarks/robosuite_common/perturb.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["_collect_perturb"] = m
    spec.loader.exec_module(m)
    return m


def worker_env() -> dict:
    """Environment of the Isaac Sim worker processes."""
    env = dict(os.environ)
    for k in ("VIRTUAL_ENV", "PYTHONHOME"):
        env.pop(k, None)
    env.update(PYTHONPATH=os.pathsep.join([str(REPO)] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]),
               PYTHONDONTWRITEBYTECODE="1", PYTHONWARNINGS="ignore",
               OMNI_KIT_ACCEPT_EULA="YES", ACCEPT_EULA="Y", PYTHONNOUSERSITE="1", OMP_NUM_THREADS="2",
               MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
    return env


def install_backend() -> None:
    """Make the repository root importable (sim_adapters.backends.yamlab)."""
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))


# ---------------------------------------------------------------- simulator state (30-D)
def sim_state(ep) -> np.ndarray:
    e = ep.env
    origin = e.scene.env_origins[0].cpu().numpy()
    parts = []
    for o in ("pot", "cooktop"):
        rs = e.scene[o].data.root_state_w[0, :7].cpu().numpy().astype(np.float64)
        rs[:3] -= origin
        parts.append(rs)
    for a in ("left", "right"):
        parts.append(e.scene[f"{a}_arm"].data.joint_pos[0, :8].cpu().numpy().astype(np.float64))
    return np.concatenate(parts)


# ---------------------------------------------------------------- perturbations on 14-D joint targets
class JointPerturber:
    def __init__(self, specs, active, rng, noise, ep):
        self.specs, self.active, self.rng, self.noise, self.ep = list(specs), bool(active), rng, float(noise), ep
        self.fired, self.pending, self.running, self.log = set(), [], [], []
        self.last_push = np.zeros(14)       # the push part of the last executed target (not the privileged code's)

    def step_started(self, name, aliases=(), object_name=None):
        if not self.active:
            return
        for i, s in enumerate(self.specs):
            if i not in self.fired and s.matches(name, aliases):
                self.fired.add(i)
                self.pending.append((s, object_name))

    @staticmethod
    def _arm_for(kind, hist):
        if kind == "hand_left":
            return 0
        if kind == "hand_right":
            return 1
        if len(hist) < 2:
            return 1
        h = np.asarray(hist[-10:])
        return 0 if np.abs(np.diff(h[:, 0:6], axis=0)).sum() > np.abs(np.diff(h[:, 7:13], axis=0)).sum() else 1

    def joint_offset(self, arm: int, q6, dx) -> np.ndarray:
        """Joint offset that moves the arm's tool point (connector TCP) by dx (world) at joints q6, orientation kept."""
        from sim_adapters.backends.yamlab import kin
        from sim_adapters.backends.yamlab.connector import TCP_OFFSET
        side = ("left", "right")[arm]
        base = self.ep.bases[side]
        q6 = np.asarray(q6, float)
        T = kin.fk(q6, base) @ kin.tf(TCP_OFFSET, (1, 0, 0, 0))
        Tg = T.copy()
        Tg[:3, 3] += dx
        q, ok, pe, re = kin.ik(Tg, q6, base, TCP_OFFSET, restarts=0)
        if ok and np.abs(q - q6).max() < 0.5:
            return q - q6
        J = kin.jacobian(q6, base, TCP_OFFSET)          # fallback: one damped least-squares step
        return J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), np.r_[dx, 0.0, 0.0, 0.0])

    def move_object(self, name, dx) -> str | None:
        import torch
        name = name if name in ("pot", "cooktop") else "pot"
        o = self.ep.env.scene[name]
        ids = torch.tensor([0], device=o.device)
        rs = o.data.root_state_w[0:1].clone()
        rs[:, :3] += torch.as_tensor(np.asarray(dx, np.float32), device=o.device)
        o.write_root_pose_to_sim(rs[:, :7], env_ids=ids)
        o.write_root_velocity_to_sim(torch.zeros((1, 6), device=o.device), env_ids=ids)
        return name

    def execute(self, clean, t, hist):
        direction = perturb_module().direction
        a = np.array(clean, dtype=np.float64)
        moved = False
        for s, obj in self.pending:
            dx = direction(s.dir, self.rng) * s.mm / 1000.0
            entry = {"step_name": s.step, "kind": s.kind, "mm": s.mm, "dir": s.dir, "t": t,
                     "vector_mm": np.round(dx * 1000.0, 2).tolist()}
            if s.kind.startswith("hand"):
                arm = self._arm_for(s.kind, hist)
                dq = self.joint_offset(arm, a[7 * arm:7 * arm + 6], dx)
                w = np.array([min(1.0, (k + 1) / RAMP, (s.steps - k) / RAMP) for k in range(s.steps)])
                self.running.append({"arm": arm, "dq": dq, "w": w, "k": 0})
                entry.update(steps=s.steps, arm=("left", "right")[arm], dq=np.round(dq, 4).tolist())
            else:
                entry["object"] = self.move_object(obj, dx)
                moved = entry["object"] is not None
            self.log.append(entry)
        self.pending = []
        pushed = bool(self.running) or moved
        self.last_push = np.zeros(14)
        for r in self.running:
            self.last_push[7 * r["arm"]:7 * r["arm"] + 6] += r["w"][r["k"]] * r["dq"]
            r["k"] += 1
        a += self.last_push
        self.running = [r for r in self.running if r["k"] < len(r["w"])]
        if self.noise > 0:
            a[0:6] += self.noise * self.rng.normal(size=6)
            a[7:13] += self.noise * self.rng.normal(size=6)
        return a, pushed

    def attrs(self):
        return json.dumps(self.log)


# ---------------------------------------------------------------- worker (one Isaac Sim process)
def worker(cfg: dict) -> None:
    install_backend()
    import gap
    from gap.runtime import tracing

    Spec = perturb_module().Spec
    from sim_adapters.backends.yamlab import kin
    from sim_adapters.backends.yamlab import runtime as rt
    from sim_adapters.backends.yamlab.connector import build
    from sim_adapters.backends.yamlab.episode import CAMERAS, Episode

    task = json.loads(Path(cfg["task_spec"]).read_text())
    gp = task.get("graph_profile")
    from sim_adapters import profiles
    profile = profiles.run_profile(cfg.get("profile") or ((gp or {}).get("name", "vision") if isinstance(gp, dict)
                                                          else "vision"))
    rt.install_guard(profile)
    print(f"graph profile {profile}", flush=True)
    built = threading.Event()
    startup_limit = float(os.environ.get("YAM_STARTUP_S", "900"))

    def startup_watchdog():
        if not built.wait(startup_limit):
            print(f"startup watchdog: environment not built after {startup_limit:.0f} s; exiting", flush=True)
            import faulthandler
            faulthandler.dump_traceback(file=sys.stdout, all_threads=True)
            sys.stdout.flush()
            os._exit(4)
    threading.Thread(target=startup_watchdog, daemon=True).start()
    ep = Episode(device=0)
    built.set()
    print(f"environment built in {ep.build_seconds:.0f} s", flush=True)
    record = bool(cfg.get("raw_dir"))
    images = record and not cfg.get("no_images")
    rec_dir = Path(cfg["rec_dir"]) if cfg.get("rec_dir") else None   # privileged code check --record: episodes to keep
    rec_first = {int(x) for x in cfg.get("rec_first") or []}
    running: list[str] = []
    rec: dict = {"over": True}
    start0, end0 = tracing.DagTrace.start_node, tracing.DagTrace.end_node
    objects = cfg.get("step_objects") or {}

    def start_node(trace, name, *a, **k):
        running.append(name)
        pert = rec.get("pert")
        if pert is not None and not rec["over"]:
            parts = name.split(".")
            aliases = tuple(dict.fromkeys([parts[-1], parts[0]] if len(parts) > 1 else []))
            obj = objects.get(name) or next((objects[x] for x in aliases if x in objects), None)
            pert.step_started(name, aliases, object_name=obj)
        return start0(trace, name, *a, **k)

    def end_node(trace, name, *a, **k):
        if name in running:
            del running[len(running) - 1 - running[::-1].index(name)]
        return end0(trace, name, *a, **k)

    tracing.DagTrace.start_node, tracing.DagTrace.end_node = start_node, end_node

    # the state on the terminating step, before Isaac Lab's auto-reset replaces the scene (read-only hook)
    env = ep.env
    reset0 = env._reset_idx

    def reset_idx(env_ids, *a, **k):
        if not rec.get("over", True):
            try:
                rec["pre_reset"] = sim_state(ep)
            except Exception:  # noqa: BLE001
                pass
        return reset0(env_ids, *a, **k)
    env._reset_idx = reset_idx

    step0, observe0 = Episode.step, Episode.observe

    def step(self, action14):
        if rec["over"] or self.done:
            raise _EpisodeOver()
        clean = np.asarray(action14, dtype=np.float64).reshape(14).copy()
        clean[6] = float(np.clip(clean[6], kin.FINGER_OPEN, kin.FINGER_CLOSED))     # as Episode.step clips
        clean[13] = float(np.clip(clean[13], kin.FINGER_OPEN, kin.FINGER_CLOSED))
        t = len(rec["clean"])
        executed, pushed = rec["pert"].execute(clean, t, rec["hist"])
        rec["hist"].append(clean)
        ok = step0(self, executed)
        # the connector plans and holds from Episode.last_action: give it the target without the push, so the privileged code
        # does not adopt the push as its own command (otherwise a 20 mm push moved the hand 40-65 mm)
        self.last_action = np.asarray(self.last_action, np.float64) - rec["pert"].last_push
        if self.terminated:                 # the terminating step: its observation is the reset scene (not kept)
            rec["final_state"] = rec.get("pre_reset")
            if rec["final_state"] is None:
                rec["final_state"] = rec["states"][-1] if rec["states"] else sim_state(self)
            rec["over"] = True
            raise _EpisodeOver()
        rec["states"].append(sim_state(self))
        rec["nodes"].append(running[-1] if running else NO_NODE)
        rec["clean"].append(clean)
        rec["executed"].append(np.asarray(executed, np.float64))
        rec["perturbed"].append(bool(pushed))
        if record:
            rec["state14"].append(self.state14())
        if images:
            p = self.obs["policy"]
            for c in CAMERAS:
                img = p[f"{c}_camera_rgb"][0].cpu().numpy()
                if img.dtype != np.uint8:
                    img = (img * 255).astype(np.uint8) if img.max() <= 1.0 else img.astype(np.uint8)
                rec["img"][c].append(img[..., :3])
        if rec_dir is not None:             # privileged code check --record: the policy's frames as JPEG (as eval.py)
            p = self.obs["policy"]
            for c in CAMERAS:
                img = p[f"{c}_camera_rgb"][0].cpu().numpy()
                if img.dtype != np.uint8:
                    img = (img * 255).astype(np.uint8) if img.max() <= 1.0 else img.astype(np.uint8)
                rec["jpg"][c].append(_jpeg(img[..., :3]))
        if self.done:                       # horizon
            rec["final_state"] = rec["states"][-1]
        return ok

    def observe(self):
        if rec["over"] or self.done:
            raise _EpisodeOver()
        return observe0(self)

    Episode.step, Episode.observe = step, observe
    progress = {"t": time.time()}
    ep.frame_observers.append(lambda e, a: progress.__setitem__("t", time.time()))
    keep_obs = list(ep.frame_observers)
    limit = float(os.environ.get("YAM_WATCHDOG_S", "300"))

    def watchdog():
        while True:
            time.sleep(30)
            if time.time() - progress["t"] > limit:
                print(f"watchdog: no frame for {limit:.0f} s; exiting", flush=True)
                import faulthandler
                faulthandler.dump_traceback(file=sys.stdout, all_threads=True)
                sys.stdout.flush()
                os._exit(4)
    threading.Thread(target=watchdog, daemon=True).start()
    specs = [Spec.parse(x) for x in cfg.get("perturb", [])]
    skills = cfg["skills"]
    graph = Path(cfg["graph"])
    rows = Path(cfg["rows"])
    raw_dir = Path(cfg["raw_dir"]) if record else None
    cams = rt._cameras(task)
    for seed in cfg["seeds"]:
        t0 = time.time()
        rng = np.random.default_rng(int(seed))
        active = bool(specs) and rng.random() < float(cfg.get("perturb_share", 1.0))
        out = {"seed": int(seed), "success": False}
        progress["t"] = time.time()
        try:
            rec.clear()
            rec.update(over=True)
            ep.reset(seed)
            pert = JointPerturber(specs, active, rng, float(cfg.get("action_noise", 0.0)), ep)
            rec.update(states=[], clean=[], executed=[], perturbed=[], nodes=[], hist=[], state14=[],
                       img={c: [] for c in CAMERAS}, jpg={c: [] for c in CAMERAS}, pert=pert, final_state=None,
                       pre_reset=None)
            running.clear()
            conn = build(ep, cameras=cams)
            rt._filter_tools(conn, profile)
            box: dict = {}
            rec["over"] = False

            def execute():
                try:
                    box["result"] = gap.execute(str(graph), conn, skills=skills or None,
                                                trace_dir=Path(cfg["trace_dir"]) / str(seed), checkpoints="warn")
                except BaseException as exc:  # noqa: BLE001
                    box["error"] = exc

            th = threading.Thread(target=execute, name="gap-graph", daemon=True)
            th.start()
            conn.serve(th)
            th.join()
            rec["over"] = True
            ok = ep.success()
            err = box.get("error")
            if err is None and getattr(box.get("result"), "error", None) is not None:
                err = box["result"].error
            reason = ("first_success" if ok else "terminated (object off the table)" if ep.terminated
                      else "horizon" if ep.frames >= ep.horizon
                      else f"{type(err).__name__}: {err}" if err is not None and not isinstance(err, _EpisodeOver)
                      else "graph ended without success")
            fired = active and any(rec["perturbed"])
            out.update(success=bool(ok), steps=len(rec["clean"]), frames=int(ep.frames), reason=reason[:500],
                       perturb_active=bool(active), perturbed=bool(fired))
            if ok and raw_dir is not None:
                T = len(rec["clean"])
                tmp = raw_dir / f"episode_{seed}.tmp.npz"
                if images:
                    np.savez(tmp, actions=np.stack(rec["clean"]).astype(np.float32),
                             state=np.stack(rec["state14"]).astype(np.float32),
                             top_rgb=np.stack(rec["img"]["top"]), left_rgb=np.stack(rec["img"]["left_wrist"]),
                             right_rgb=np.stack(rec["img"]["right_wrist"]), seed=np.array(int(seed)))
                    tmp.replace(raw_dir / f"episode_{seed}.npz")
                np.savez(raw_dir / f"episode_{seed}.lowdim.npz", clean=np.stack(rec["clean"]),
                         executed=np.stack(rec["executed"]), states=np.stack(rec["states"]),
                         state14=np.stack(rec["state14"]), final_state=np.asarray(rec["final_state"]),
                         perturbed=np.array(rec["perturbed"], bool), nodes=np.array(rec["nodes"]),
                         perturbations=np.array(pert.attrs()), success_frame=np.array(ep.success_frame or -1))
                out["raw"] = T
            if rec_dir is not None and (not ok or int(seed) in rec_first) and rec["clean"]:
                write_check_episode(rec_dir / f"ep_{seed}.hdf5", seed, bool(ok), rec, pert.attrs())
        except Exception as exc:  # noqa: BLE001 - a crashed episode is a failed attempt
            out.update(success=False, reason=f"{type(exc).__name__}: {exc}"[:500], traceback=traceback.format_exc()[-1500:])
        finally:
            ep.frame_observers[:] = keep_obs
            rec["over"] = True
            for k in ("img", "jpg", "state14", "states"):
                rec.pop(k, None)
        out["seconds"] = round(time.time() - t0, 1)
        with rows.open("a") as fh:
            fh.write(json.dumps(out) + "\n")
        print(json.dumps({k: v for k, v in out.items() if k != "traceback"}), flush=True)
        if "CUDA error" in out.get("reason", "") or "out of memory" in out.get("reason", ""):
            os._exit(3)     # a dead GPU context: the main process reruns the remaining seeds
    os._exit(0)             # Isaac Sim's shutdown can hang; every row is on disk


def _jpeg(img: np.ndarray) -> np.ndarray:
    import cv2
    ok, buf = cv2.imencode(".jpg", np.ascontiguousarray(img[:, :, ::-1]), [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    return np.frombuffer(buf.tobytes(), np.uint8)


def write_check_episode(path: Path, seed, success: bool, rec: dict, perturbations: str) -> None:
    """One recorded code-check episode (fx code-check --record): group ep with actions = the privileged code's own
    commands, step_index + attr step_names, attrs seed, success, perturbations, and the policy's frames obs/top,
    obs/left, obs/right (JPEG bytes, as recorded evals; `fx video --check JOB --seed S`)."""
    import h5py
    idx, names = node_labels([str(x) for x in rec["nodes"]])
    tmp = path.with_suffix(".tmp")
    with h5py.File(tmp, "w") as h:
        g = h.create_group("ep")
        g.create_dataset("actions", data=np.stack(rec["clean"]).astype(np.float32))
        g.create_dataset("executed_actions", data=np.stack(rec["executed"]).astype(np.float32))
        g.create_dataset("states", data=np.stack(rec["states"]))
        g.create_dataset("perturbed", data=np.array(rec["perturbed"], bool))
        g.create_dataset("step_index", data=idx)
        g.attrs.update(seed=int(seed), success=bool(success), step_names=json.dumps(names), perturbations=perturbations,
                       num_samples=len(rec["clean"]))
        vlen = h5py.vlen_dtype(np.dtype("uint8"))
        for c, name in zip(("top", "left_wrist", "right_wrist"), ("top", "left", "right")):
            fr = rec["jpg"][c][:len(rec["clean"])]
            ds = g.create_dataset(f"obs/{name}", (len(fr),), dtype=vlen)
            for i, x in enumerate(fr):
                ds[i] = x
    tmp.replace(path)


# ---------------------------------------------------------------- main process
def node_labels(nodes):
    visits, names, idx, last, cur = {}, [], np.zeros(len(nodes), dtype=np.int32), None, None
    for t, n in enumerate(nodes):
        if n != last:
            visits[n] = visits.get(n, 0) + 1
            cur = n if visits[n] == 1 else f"{n}#{visits[n]}"
            if cur not in names:
                names.append(cur)
            last = n
        idx[t] = names.index(cur)
    return idx, names


PER_PROCESS = int(os.environ.get("YAM_EPISODES_PER_JOB", "20"))


def run_round(seeds, workers, cfg, work, rnd):
    """Start the round's worker processes: seeds split into groups of <= PER_PROCESS, at most `workers` running at once
    (the rest are started by poll_round as running ones finish)."""
    # Groups follow seed order: consecutive blocks of workers x PER_PROCESS seeds, each interleaved over `workers`
    # groups, so the processes running together cover the lowest pending seeds (the LeRobot stream is in seed order).
    block = max(1, workers * PER_PROCESS)
    groups = []
    for b in range(0, len(seeds), block):
        chunk = seeds[b:b + block]
        groups += [chunk[i::workers] for i in range(workers) if chunk[i::workers]]
    state = {"groups": groups, "next": 0, "procs": [], "workers": workers, "cfg": cfg, "work": work, "rnd": rnd}
    poll_round(state)
    return state


def poll_round(state):
    """Start queued groups while fewer than `workers` processes run. Returns True while any process runs or is queued.
    A worker that exited without a row for some of its seeds: rerun them once at once, record a second loss as failed."""
    running = [p for p in state["procs"] if p[0].poll() is None]
    seen = state.setdefault("inspected", set())
    rerun = state.setdefault("rerun", set())
    for pr, _, rows in state["procs"]:
        if pr.poll() is None or rows in seen:
            continue
        seen.add(rows)
        have = {r["seed"] for r in read_rows(rows)}
        for s_ in state.get("seeds_of", {}).get(rows, []):
            if s_ in have:
                continue
            if s_ not in rerun:
                rerun.add(s_)
                state["groups"].append([s_])
            else:
                with open(rows, "a") as fh:
                    fh.write(json.dumps({"seed": s_, "success": False, "reason": "simulator worker crashed twice"}) + "\n")
    while len(running) < state["workers"] and state["next"] < len(state["groups"]):
        k, g = state["next"], state["groups"][state["next"]]
        state["next"] += 1
        cfg, work, rnd = state["cfg"], state["work"], state["rnd"]
        c = dict(cfg, seeds=g, rows=str(work / f"rows_r{rnd}_w{k}.jsonl"))
        cf = work / f"worker_r{rnd}_w{k}.json"
        cf.write_text(json.dumps(c))
        log = open(work / f"worker_r{rnd}_w{k}.log", "w")
        pr = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--worker", str(cf)],
                              stdout=log, stderr=subprocess.STDOUT, cwd=str(work), env=worker_env())
        state["procs"].append((pr, log, c["rows"]))
        state.setdefault("seeds_of", {})[c["rows"]] = list(g)
        running.append(state["procs"][-1])
        time.sleep(5)
    return bool(running) or state["next"] < len(state["groups"])


def read_rows(path):
    p = Path(path)
    if not p.exists():
        return []
    out = []
    for line in p.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


def write_demo(f, i, seed, low):
    T = len(low["clean"])
    d = f["data"].create_group(f"demo_{i}")
    d.create_dataset("actions", data=low["clean"].astype(np.float32))
    d.create_dataset("executed_actions", data=low["executed"].astype(np.float32))
    d.create_group("obs").create_dataset("state", data=low["state14"].astype(np.float32))
    d.create_dataset("states", data=low["states"])
    d.create_dataset("final_state", data=low["final_state"])
    d.create_dataset("perturbed", data=low["perturbed"])
    idx, names = node_labels([str(x) for x in low["nodes"]])
    d.create_dataset("step_index", data=idx)
    d.attrs["step_names"] = json.dumps(names)
    d.attrs["seed"] = int(seed)
    d.attrs["num_samples"] = int(T)
    d.attrs["success_frame"] = int(low["success_frame"])
    d.attrs["perturbations"] = str(low["perturbations"])


def write_check_records(rec_dir: Path, path: Path, order, results, k: int) -> None:
    """Check --record K: the failed episodes (the first 50 in seed order) and the first K episodes, as data/ep_<seed>
    of PATH."""
    import h5py
    failed = [s for s in order if not results.get(s, {}).get("success")][:50]
    keep = [s for s in order if s in set(failed) or s in set(order[:k])]
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with h5py.File(path, "a") as f:
        d = f.require_group("data")
        for s in keep:
            src = rec_dir / f"ep_{s}.hdf5"
            if not src.exists() or f"ep_{s}" in d:
                continue
            with h5py.File(src, "r") as h:
                h.copy(h["ep"], d, name=f"ep_{s}")
            n += 1
    for x in rec_dir.glob("ep_*.hdf5"):
        x.unlink(missing_ok=True)
    print(f"recorded {n} episodes into {path} (data/ep_<seed>; failed ones and the first {k})", flush=True)


def main() -> None:
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        try:
            worker(json.loads(Path(sys.argv[2]).read_text()))
        except BaseException:  # noqa: BLE001 - SimulationApp.close() would end the process before the traceback
            traceback.print_exc()
            sys.stdout.flush(); sys.stderr.flush()
            os._exit(1)
        return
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
    p.add_argument("--seeds", default="")
    p.add_argument("--profile", choices=["vision", "privileged"], default="privileged",
                   help="graph profile (the initial privileged code: vision; later code versions: privileged)")
    p.add_argument("--like", default="",
                   help="reference LeRobot dataset whose feature metadata and task string are copied (optional)")
    p.add_argument("--record", type=int, default=0, help="--check: keep failed episodes (first 50) + the first K")
    p.add_argument("--record-out", default="", help="--check --record: the file (default OUT)")
    a = p.parse_args()
    Spec = perturb_module().Spec
    try:
        [Spec.parse(x) for x in a.perturb]
    except ValueError as e:
        raise SystemExit(str(e))
    if not 0.0 <= a.action_noise <= 0.2 or not 0.0 < a.perturb_share <= 1.0:
        raise SystemExit("--action-noise must be in [0, 0.2] rad, --perturb-share in (0, 1]")
    if a.task not in TASKS:
        raise SystemExit(f"unknown task {a.task} (have {sorted(TASKS)})")
    check = a.check != 0
    n = a.n if a.n else (a.check if a.check > 0 else 0)
    if n < 1:
        raise SystemExit("N >= 1 required")
    program = Path(a.program).resolve()
    graph = program / "workflow"
    if not (graph / "workflow.json").exists():
        raise SystemExit(f"no workflow/workflow.json in {program}")
    out = Path(a.out).resolve() if a.out else Path.cwd() / "check.hdf5"
    work = out.parent / "_work"
    work.mkdir(parents=True, exist_ok=True)
    gt = json.loads((program / "gap_program.json").read_text()) if (program / "gap_program.json").exists() else {}
    task_spec = REPO / "sim_adapters" / "tasks" / "yamlab" / "put_pot_on_cooktop.json"
    task = json.loads(task_spec.read_text())
    skills = ([str(program / "skills")] if (program / "skills").is_dir() else []) + \
        list((task.get("graph_profile") or {}).get("skill_registries") or []) + \
        [x for x in os.environ.get("OPEN_ROBOT_SKILLS", "").split(os.pathsep) if x]
    listed = [int(s) for s in a.seeds.split(",") if s.strip()]
    seeds_all = listed or None
    max_att = a.max_attempts or (n if check else int(1.5 * n) + 16)
    for lo, hi in RESERVED:
        span = listed or [a.seed_start, a.seed_start + max(max_att, 10 * n)]
        bad = [s for s in span if lo <= s < hi] if listed else ([lo] if span[0] < hi and span[1] >= lo else [])
        if bad:
            raise SystemExit(f"seeds {bad[:3]} are in a reserved block ({lo:,}-{hi:,})")
    raw_dir = None if check else work / "raw"
    if raw_dir:
        raw_dir.mkdir(exist_ok=True)
    profile = "" if a.profile == "vision" else "privileged"   # "": the task spec's own profile (vision)
    print(f"privileged code {program.name}: graph profile {a.profile}", flush=True)
    cfg = {"graph": str(graph), "skills": skills, "profile": profile, "task_spec": str(task_spec),
           "trace_dir": str(work / "traces"), "perturb": a.perturb, "perturb_share": a.perturb_share,
           "action_noise": a.action_noise, "step_objects": gt.get("step_objects") or {},
           "raw_dir": str(raw_dir) if raw_dir else ""}
    if check and a.record:   # check --record K: failed episodes (the first 50 by seed) and the first K
        if not 0 <= a.record <= 50:
            raise SystemExit("--record must be 0..50")
        rec_dir = work / "check_rec"
        rec_dir.mkdir(exist_ok=True)
        first = listed[:a.record] if listed else list(range(a.seed_start, a.seed_start + a.record))
        cfg.update(rec_dir=str(rec_dir), rec_first=first)
    conv = None
    if not check:
        env = dict(os.environ, PYTHONPATH=str(REPO))
        for k in ("PYTHONHOME", "VIRTUAL_ENV", "CONDA_PREFIX", "LD_PRELOAD", "PYTHONNOUSERSITE"):
            env.pop(k, None)
        conv = subprocess.Popen([LEROBOT_PY, str(HERE / "stream_to_lerobot.py"), str(out.parent / "lerobot"),
                                 *(["--like", a.like] if a.like else [])], stdin=subprocess.PIPE, text=True,
                                cwd=str(REPO), env=env)
    import h5py
    results: dict[int, dict] = {}
    kept: list[int] = []
    fed: set[int] = set()
    next_seed = a.seed_start
    attempts = 0
    rnd = 0
    t0 = time.time()
    f = None if check else h5py.File(str(out) + ".part", "w")
    if f is not None:
        f.create_group("data")
    order: list[int] = []
    rerun: set[int] = set()
    pending_rerun: list[int] = []
    while attempts < max_att and (check and attempts < n or not check and len(kept) < n):
        want = (n - attempts) if check else min(max_att - attempts, max(a.workers, int(np.ceil((n - len(kept)) * 1.3))))
        if seeds_all is not None:
            seeds = seeds_all[attempts:attempts + want]
            if not seeds:
                break
        else:
            rr = pending_rerun[:want]
            del pending_rerun[:len(rr)]
            fresh = list(range(next_seed, next_seed + want - len(rr)))
            next_seed += len(fresh)
            seeds = sorted(rr + fresh)
        order += seeds
        attempts += len(seeds)
        rs = run_round(seeds, max(1, min(a.workers, len(seeds))), cfg, work, rnd)
        rnd += 1
        while True:
            if not check and len(kept) >= n:   # enough demos kept: start no further workers (running ones finish)
                rs["next"] = len(rs["groups"])
            alive = poll_round(rs)
            for _, _, rows in rs["procs"]:
                for r in read_rows(rows):
                    results.setdefault(r["seed"], r)
            if not check:   # feed kept episodes in seed order (first N successes by seed)
                for s in order:
                    if s not in results:
                        break
                    if s in fed:
                        continue
                    fed.add(s)
                    lowp, rawp = raw_dir / f"episode_{s}.lowdim.npz", raw_dir / f"episode_{s}.npz"
                    if results[s].get("success") and len(kept) < n:
                        low = dict(np.load(lowp, allow_pickle=False))
                        write_demo(f, len(kept), s, low)
                        lowp.unlink(missing_ok=True)
                        if conv is not None:
                            conv.stdin.write(json.dumps({"npz": str(rawp), "seed": s}) + "\n")
                            conv.stdin.flush()
                        kept.append(s)
                    elif results[s].get("success"):
                        for x in (rawp, lowp):
                            x.unlink(missing_ok=True)
                    f.flush()
            if not alive:
                break
            time.sleep(5)
        for _, log, _ in rs["procs"]:
            log.close()
        lost = [s_ for s_ in seeds if s_ not in results]
        if lost:     # a worker died or its watchdog fired: rerun those seeds once, then count them failed
            again = [s_ for s_ in lost if s_ not in rerun]
            for s_ in lost:
                if s_ in rerun:
                    results[s_] = {"seed": s_, "success": False, "reason": "simulator worker crashed twice"}
            rerun.update(again)
            if again:
                print(f"worker crash: rerunning seeds {again}", flush=True)
                order = [s_ for s_ in order if s_ not in again]
                attempts -= len(again)
                if seeds_all is not None:
                    seeds_all = [s_ for s_ in seeds_all if s_ not in again]
                    seeds_all = seeds_all[:attempts] + again + seeds_all[attempts:]
                else:
                    pending_rerun.extend(again)
    ok = sum(1 for s in order if results.get(s, {}).get("success"))
    fired = [s for s in order if results.get(s, {}).get("perturbed")]
    pf = sum(1 for s in fired if results[s].get("success"))
    missed = sum(1 for s in order if results.get(s, {}).get("perturb_active") and not results[s].get("perturbed"))
    secs = [results[s]["seconds"] for s in order if "seconds" in results.get(s, {})]
    if secs:
        print(f"seconds per episode per process: mean {np.mean(secs):.0f}, median {np.median(secs):.0f}", flush=True)
    print(perturb_module().episodes_line(pf, len(fired), missed), flush=True)   # always (0/0 without --perturb)
    if check:
        if a.record:
            write_check_records(work / "check_rec", Path(a.record_out).resolve() if a.record_out else out, order,
                                results, a.record)
        print(f"{ok}/{len(order)} succeeded", flush=True)
        reasons: dict[str, int] = {}
        for s in order:
            r = results.get(s, {"reason": "no result"})
            if not r.get("success"):
                key = str(r.get("reason", ""))[:120]
                reasons[key] = reasons.get(key, 0) + 1
        print("failures: " + json.dumps(reasons), flush=True)
        return
    rc = 0
    if conv is not None:
        conv.stdin.write(json.dumps({"finish": True}) + "\n")
        conv.stdin.close()
        rc = conv.wait()
    f["data"].attrs["total"] = int(sum(f["data"][k].attrs["num_samples"] for k in f["data"]))
    f["data"].attrs["env_args"] = json.dumps({"env_name": TASKS[a.task], "type": "yamlab", "benchmark": "YAMLab",
                                              "fps": 30, "env_kwargs": {}})
    f["data"].attrs["problem_info"] = json.dumps({"language_instruction": INSTRUCTION})
    f["data"].attrs["state_layout"] = json.dumps(
        {"states": STATE_TEXT, "actions": "14-D absolute joint targets (clean labels), [L arm 6, L finger, R arm 6, R finger]",
         "obs/state": "14-D [L arm 6, L finger, R arm 6, R finger] (the policy's state)"})
    f.close()
    os.replace(str(out) + ".part", out)
    # successful episodes recorded after the N-th kept one (workers still in flight) are never used
    extra = [x for x in raw_dir.glob("episode_*") if x.is_file()]
    for x in extra:
        x.unlink(missing_ok=True)
    if extra:
        print(f"deleted {len(extra)} unused raw files (episodes past the {n} kept)", flush=True)
    print(f"attempts {len(order)} kept {len(kept)}  ({(time.time() - t0) / 60:.1f} min)", flush=True)
    if rc != 0:
        raise SystemExit(f"stream_to_lerobot failed (exit {rc})")
    if len(kept) < n:
        raise SystemExit(f"only {len(kept)} of {n} episodes succeeded in {len(order)} attempts")


if __name__ == "__main__":
    main()
