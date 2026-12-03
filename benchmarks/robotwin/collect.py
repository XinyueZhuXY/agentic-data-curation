"""Collect demos from RoboTwin privileged code, optionally with action noise and perturbations.

  python -m benchmarks.robotwin.collect TASK PROGRAM_DIR N OUT.hdf5 --seed-start S [--action-noise SIGMA]
      [--perturb SPEC ...] [--perturb-share P] [--workers K] [--gpus 0,1] [--task-config demo_clean]
      [--check [--seeds A,B,..] [--record K [--record-out FILE]]]
  python -m benchmarks.robotwin.collect multitask PROGRAM_DIR N OUT.hdf5 --seed-start S [same flags]   (multitask.py)

PROGRAM_DIR is GaP graph privileged code: PROGRAM_DIR/workflow/workflow.json plus PROGRAM_DIR/gap_program.json
{"self_learning": {"task": TASK_JSON, "profile": "vision"}, "render_cap": 2, "python": PY}
(TASK_JSON relative to sim_adapters/tasks/; PY, optional, may use $GAP_PYTHON: an interpreter with RoboTwin and GaP,
collect.py re-executes itself under it when this one lacks GaP). The graph runs through the RoboTwin connector of
sim_adapters (sim_adapters/backends/robotwin: RoboTwin's own
move()/planner calls, the env built by this folder's rt_common, the profile's tool filter) in one pass; frames are
recorded by code_hooks at RoboTwin's own recording points, step names = the graph's nodes (`<subgraph>.<node>`).
Success = check_success() when the graph finishes, within the task's evaluation step limit. --check runs the
episodes and keeps nothing (code checks; any program, with the same --action-noise / --perturb / --perturb-share
semantics as a collect: code_check.py uses it for noisy/pushed checks).
Check options: --seeds A,B,.. runs exactly those scene seeds (in that order; N = their count) instead of
SEED_START..SEED_START+N-1; --record K [--record-out FILE] (FILE default OUT) writes every failed episode (the first 50
in seed order) and the first K episodes to FILE as data/ep_<seed>: actions (T,14) = the program's own commands
(cmd_action), step_index (T,), obs/<camera> JPEG frames (head_camera, left_camera, right_camera, front_camera; what
`fx video --check` shows), attrs seed, success, step_names, perturbations.
Collects and checks always print `perturbed episodes completed P/Q` (robosuite_common/perturb.py episodes_line):
Q = episodes in which a perturbation acted (a hand push ran on an arm, or an object was moved), P = those that
succeeded; episodes drawn for a perturbation whose step never came are reported after it.
PROGRAM_DIR may instead hold <task>.py, an edited copy of RoboTwin's envs/<task>.py (scripted privileged code). Unperturbed,
noise-free collection then runs RoboTwin's two-pass procedure (plan, then replay the saved joint paths while
recording), as script/collect_data.py does; with --perturb or --action-noise it runs in one pass, so every later
move() is planned from the perturbed state.
Only successful episodes are kept.

Outputs
  OUT.hdf5                data/demo_i/{actions, commanded, states, obs/<key>, step_index, perturbed}
                          attrs num_samples, seed, perturbations (JSON), step_names (JSON); data attr env_args.
                          actions = next measured joint state (RoboTwin's label), except the privileged code's commanded
                          target on pushed or noised steps; commanded = clean targets
  OUT_native/episodes/seed<S>.hdf5   the same episodes in RoboTwin's own file layout (+ cmd_action, step_index,
                          perturbed, noised, sim_state); what the RoboTwin policies train on (prepare_native.py,
                          prepare_pi05.py)
Prints attempts / kept at the end.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(1, os.path.dirname(os.path.dirname(HERE)))   # the repository root (sim_adapters)
import rt_common  # noqa: E402


def is_graph_program(code_dir) -> bool:
    return os.path.isfile(os.path.join(code_dir, "workflow", "workflow.json"))


def episodes_line(pok: int, pn: int, missed: int = 0) -> str:
    """robosuite_common/perturb.py episodes_line (the same line on every benchmark)"""
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "shared_perturb_line", os.path.join(HERE, "..", "robosuite_common", "perturb.py"))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m.episodes_line(pok, pn, missed)
    except Exception:  # noqa: BLE001
        return (f"perturbed episodes completed {pok}/{pn}"
                + (f"; {missed} episodes chosen for a perturbation never reached its step (not a step of their "
                   f"demonstrator?), so they were not perturbed" if missed else ""))


def check_order(a) -> list:
    """the scene seeds of this check, in order: --seeds, else SEED_START..SEED_START+N-1"""
    if getattr(a, "seeds", None):
        return [int(x) for x in str(a.seeds).split(",") if x.strip()]
    return list(range(a.seed_start, a.seed_start + a.n))


def recording(a) -> bool:
    return bool(a.check and int(getattr(a, "record", 0) or 0) > 0)


def write_check_episode(native_dir, hk, seed, ok) -> None:
    """--record: one check episode as native_dir/check_rec/seed<S>.hdf5 (merged into --record-out at the end)"""
    import cv2
    import h5py
    import numpy as np
    frames = hk.frames if hk else []
    if not frames:
        return
    d = os.path.join(native_dir, "check_rec")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"seed{seed}.hdf5")
    with h5py.File(path + ".tmp", "w") as f:
        f.create_dataset("actions", data=np.stack([fr["cmd_action"] for fr in frames]).astype(np.float32))
        f.create_dataset("step_index", data=np.array([fr["step_index"] for fr in frames], dtype=np.int32))
        f.create_dataset("perturbed", data=np.array([bool(fr["perturbed"]) for fr in frames]))
        o = f.create_group("obs")
        cams = frames[0].get("observation") or {}
        for c in cams:
            if not isinstance(cams[c], dict) or "rgb" not in cams[c]:
                continue
            jp = [cv2.imencode(".jpg", np.ascontiguousarray(np.asarray(fr["observation"][c]["rgb"])[:, :, ::-1]),
                               [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes() for fr in frames]
            o.create_dataset(c, data=np.array([np.frombuffer(b, np.uint8) for b in jp], dtype=object),
                             dtype=h5py.vlen_dtype(np.uint8))
        for k, v in hk.attrs().items():
            f.attrs[k] = v
        f.attrs["seed"] = int(seed)
        f.attrs["success"] = bool(ok)
    os.replace(path + ".tmp", path)


def merge_check_records(a, native_dir, recs) -> int:
    """--record K: failed episodes (the first 50 in seed order) and the first K -> FILE data/ep_<seed>"""
    import h5py
    order = check_order(a)
    res = {r["seed"]: r for r in recs}
    failed = [s for s in order if s in res and not res[s]["success"]][:50]
    keep = [s for s in order if s in set(failed) | set(order[:int(a.record)])]
    out = os.path.abspath(a.record_out or a.out)
    n = 0
    with h5py.File(out, "w") as fo:
        g = fo.create_group("data")
        for s in keep:
            p = os.path.join(native_dir, "check_rec", f"seed{s}.hdf5")
            if not os.path.exists(p):
                continue
            with h5py.File(p, "r") as fi:
                e = g.create_group(f"ep_{s}")
                for k in fi:
                    fi.copy(fi[k], e, name=k)
                for k, v in fi.attrs.items():
                    e.attrs[k] = v
                e.attrs["num_samples"] = int(fi["actions"].shape[0])
            n += 1
        g.attrs["recorded"] = n
    return n


class _Tracker:
    running: list = []

    def current(self) -> str:
        return self.running[-1] if self.running else "(no node)"


_TRACKER = None


def _node_tracker():
    """Which GaP node is running (the innermost started, unfinished node): wraps DagTrace.start_node/end_node, as
    benchmarks/robosuite_common/graph_collect.py does."""
    global _TRACKER
    if _TRACKER is not None:
        return _TRACKER
    from gap.runtime import tracing
    _TRACKER = t = _Tracker()
    t.running = []
    cls = tracing.DagTrace
    start, end = cls.start_node, cls.end_node

    def start_node(trace, name, *a, **k):
        t.running.append(name)
        return start(trace, name, *a, **k)

    def end_node(trace, name, *a, **k):
        if name in t.running:
            t.running.reverse()
            t.running.remove(name)
            t.running.reverse()
        return end(trace, name, *a, **k)
    cls.start_node, cls.end_node = start_node, end_node
    return t


def run_graph_worker(a, seeds, out_native, wid):
    """Episodes of GaP graph privileged code; same outputs as run_worker (one native file per kept episode)."""
    import numpy as np
    import h5py
    import code_hooks as th
    cfg = load_program_cfg(a.code_dir)
    sl = cfg["self_learning"]
    from sim_adapters.backends.robotwin import runtime as rtr
    # RT_RENDER_CAP: SAPIEN renderers per GPU on this host (default: the program's own render_cap)
    rtr.wait_for_gpu(int(os.environ.get("RT_RENDER_CAP") or cfg.get("render_cap", 2)), log=lambda m: print(m, flush=True))
    import gap
    from sim_adapters import profiles
    from sim_adapters.backends.robotwin.connector import build
    from sim_adapters.backends.robotwin.episode import Episode
    tracker = _node_tracker()
    from sim_adapters.spec import task_path
    task = json.load(open(task_path(sl["task"])))
    profile = profiles.run_profile(sl.get("profile", "vision"))
    if not isinstance(task.get("graph_profile"), dict):
        profiles.configure_task_profile(task, profile)
    skills = [str(p) for p in profiles.skill_paths(task)] or None
    rtr.install_guard(profile)
    specs = [th.Spec.parse(x) for x in (a.perturb or [])]
    # tasks whose success check latches mid-motion (click_bell) are checked at every frame, as RoboTwin's eval does
    ep_kw = {"check_every_frame": True} if (task.get("environment") or {}).get("check_success_every_frame") else {}
    ep = Episode(a.task, HERE, a.task_config, **ep_kw)  # enters the RoboTwin checkout (envs/ importable)
    from envs.utils.pkl2hdf5 import create_hdf5_from_dict, parse_dict_structure, append_data_to_structure
    workflow = os.path.join(a.code_dir, "workflow")
    traces = os.path.join(out_native, "traces", f"w{wid}")
    kept = 0
    log = open(os.path.join(out_native, f"attempts_w{wid}.jsonl"), "a")
    for seed in seeds:
        if kept >= a.quota:
            break
        rng = np.random.default_rng(seed)
        active = bool(specs) and rng.random() < a.perturb_share
        rec = {"seed": seed, "success": False, "perturbed_episode": active}
        t0 = time.time()
        hk = None
        try:
            def hooks(env):
                nonlocal hk
                hk = th.Hooks(env, specs, active=active, action_noise=a.action_noise, rng=rng,
                              record=not a.check or recording(a), namer=tracker.current)
            ep.reset(seed, before_frames=hooks)
            # privileged programs get the read-only sim.* tools, as when they were authored
            conn = build(ep, cameras=rtr._cameras(task), **({"privileged": True} if profile != "vision" else {}))
            rtr._filter_tools(conn, profile)
            tracker.running.clear()
            result = gap.execute(workflow, conn, skills=skills, trace_dir=os.path.join(traces, f"seed_{seed}"),
                                 checkpoints="warn")
            native = ep.success()
            ok = bool(native and ep.frames <= ep.horizon)
            rec.update(frames=int(ep.frames), native_success=bool(native), over_frame_limit=ep.frames > ep.horizon,
                       planner_failures=int(ep.plan_failures),
                       graph_error=(None if result.error is None else f"{type(result.error).__name__}: {result.error}"[:300]))
            if ok and not a.check:
                write_native(os.path.join(out_native, "episodes", f"seed{seed}.hdf5"), hk, ep.env, seed,
                             {"teacher": "gap_graph", "workflow": os.path.abspath(workflow)},
                             create_hdf5_from_dict, parse_dict_structure, append_data_to_structure)
                kept += 1
            elif ok:
                kept += 1
            rec["success"] = ok
            rec["fired"] = len(hk.log) if hk else 0
            rec["perturb_acted"] = bool(hk and hk.acted())
            if recording(a) and (not ok or seed in a.first_k):
                write_check_episode(out_native, hk, seed, ok)
            if hk:
                rec.update(hk.counts_rec())
        except Exception as e:  # noqa: BLE001
            rec["error"] = f"{type(e).__name__}: {e}"[:300]
            if any(m in str(e) for m in ("CUDA error", "CUDA out of memory", "DeviceLost", "device-side assert")):
                print(json.dumps(dict(rec, fatal=True)), flush=True)
                sys.exit(3)
            rec["perturb_acted"] = bool(hk and hk.acted())
            if recording(a) and hk is not None:
                try:
                    write_check_episode(out_native, hk, seed, False)
                except Exception:  # noqa: BLE001
                    pass
        finally:
            import shutil
            shutil.rmtree(os.path.join(traces, f"seed_{seed}"), ignore_errors=True)
        rec["wall_s"] = round(time.time() - t0, 1)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(json.dumps(rec), flush=True)
    ep.close()


def write_native(path, hk, env, seed, info, create_hdf5_from_dict, parse_dict_structure, append_data_to_structure):
    """One episode in RoboTwin's native file layout plus cmd_action, step_index, perturbed, noised, sim_state."""
    import numpy as np
    import h5py
    frames = hk.frames
    frames_obs = [{k: v for k, v in fr.items() if k not in ("sim_state", "cmd_action", "step_index", "perturbed", "noised")} for fr in frames]
    struct = parse_dict_structure(frames_obs[0])
    for fr in frames_obs:
        append_data_to_structure(struct, fr)
    with h5py.File(path + ".tmp", "w") as f:
        create_hdf5_from_dict(f, struct)
        f.create_dataset("cmd_action", data=np.stack([fr["cmd_action"] for fr in frames]))
        f.create_dataset("step_index", data=np.array([fr["step_index"] for fr in frames]))
        f.create_dataset("perturbed", data=np.array([fr["perturbed"] for fr in frames]))
        f.create_dataset("noised", data=np.array([fr.get("noised", False) for fr in frames]))
        f.create_dataset("sim_state", data=np.stack([fr["sim_state"] for fr in frames]))
        f.attrs["state_layout"] = json.dumps(rt_common.state_layout(env))
        for k, v in hk.attrs().items():
            f.attrs[k] = v
        f.attrs["seed"] = seed
        f.attrs["info"] = json.dumps(info)
    os.replace(path + ".tmp", path)


def run_worker(a, seeds, out_native, wid):
    if is_graph_program(a.code_dir):
        return run_graph_worker(a, seeds, out_native, wid)
    import numpy as np
    import code_hooks as th
    TaskCls = rt_common.load_task_class(a.task, a.code_dir)
    from envs.utils.pkl2hdf5 import create_hdf5_from_dict, parse_dict_structure, append_data_to_structure
    args = rt_common.task_args(a.task, a.task_config)
    specs = [th.Spec.parse(s) for s in (a.perturb or [])]
    one_pass = bool(specs) or a.action_noise > 0 or recording(a)   # a recorded check: the plan pass, recorded
    env = TaskCls()
    kept = 0
    log = open(os.path.join(out_native, f"attempts_w{wid}.jsonl"), "a")
    for seed in seeds:
        if kept >= a.quota:
            break
        rng = np.random.default_rng(seed)
        active = bool(specs) and rng.random() < a.perturb_share
        rec = {"seed": seed, "success": False, "perturbed_episode": active}
        t0 = time.time()
        hk = None
        try:
            if one_pass:
                env.setup_demo(now_ep_num=0, seed=seed, **dict(args, need_plan=True, save_data=False,
                                                                render_freq=0))
                hk = th.Hooks(env, specs, active=active, action_noise=a.action_noise, rng=rng,
                              record=not a.check or recording(a))
                info = env.play_once()
                ok = bool(env.plan_success and env.check_success())
            else:
                env.setup_demo(now_ep_num=0, seed=seed, **dict(args, need_plan=True, save_data=False,
                                                                render_freq=0))
                th.Hooks(env, record=False)
                env.play_once()
                ok = bool(env.plan_success and env.check_success())
                lp, rp = list(env.left_joint_path), list(env.right_joint_path)
                env.close_env()
                hk = None
                if ok and not a.check:
                    rargs = dict(args, need_plan=False, save_data=False, render_freq=0, left_joint_path=lp,
                                 right_joint_path=rp)
                    env.setup_demo(now_ep_num=0, seed=seed, **rargs)
                    env.set_path_lst(rargs)
                    hk = th.Hooks(env)
                    info = env.play_once()
                    ok = bool(env.check_success())
            if ok and not a.check:
                write_native(os.path.join(out_native, "episodes", f"seed{seed}.hdf5"), hk, env, seed,
                             info.get("info", {}) if isinstance(info, dict) else {},
                             create_hdf5_from_dict, parse_dict_structure, append_data_to_structure)
            if ok:
                kept += 1
            rec["success"] = ok
            rec["fired"] = len(hk.log) if hk else 0
            rec["perturb_acted"] = bool(hk and hk.acted())
            if recording(a) and (not ok or seed in a.first_k):
                write_check_episode(out_native, hk, seed, ok)
            if hk:
                rec.update(hk.counts_rec())
            env.close_env(clear_cache=True)
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {e}"[:300]
            if any(m in str(e) for m in ("CUDA error", "CUDA out of memory", "DeviceLost", "device-side assert")):
                print(json.dumps(dict(rec, fatal=True)), flush=True)
                sys.exit(3)
            rec["perturb_acted"] = bool(hk and hk.acted())
            if recording(a) and hk is not None:
                try:
                    write_check_episode(out_native, hk, seed, False)
                except Exception:  # noqa: BLE001
                    pass
            try:
                env.close_env()
            except Exception:
                pass
        rec["wall_s"] = round(time.time() - t0, 1)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(json.dumps(rec), flush=True)


def write_robomimic(out, native_dir, n, a):
    import glob
    import re
    import cv2
    import h5py
    import numpy as np
    files = sorted(glob.glob(os.path.join(native_dir, "episodes", "seed*.hdf5")),
                   key=lambda p: int(re.search(r"seed(\d+)", p).group(1)))[:n]
    with h5py.File(out, "w") as fo:
        g = fo.create_group("data")
        total = 0
        for i, p in enumerate(files):
            with h5py.File(p, "r") as f:
                cmd = f["cmd_action"][()].astype(np.float32)
                q = f["joint_action/vector"][()].astype(np.float32)
                pert = f["perturbed"][()].astype(bool)
                noised = f["noised"][()].astype(bool) if "noised" in f else np.zeros_like(pert)
                # label: next measured state; the privileged code's commanded (clean) target on pushed or noised steps
                act = np.where((pert | noised)[1:, None], cmd[1:], q[1:])
                d = g.create_group(f"demo_{i}")
                d.create_dataset("actions", data=act)
                d.create_dataset("commanded", data=cmd[:-1])
                d.create_dataset("states", data=f["sim_state"][()][:-1])
                d.attrs["state_layout"] = f.attrs["state_layout"]
                d.create_dataset("step_index", data=f["step_index"][()][:-1])
                d.create_dataset("perturbed", data=pert[:-1])
                o = d.create_group("obs")
                o.create_dataset("qpos", data=q[:-1])
                for c in ([] if os.environ.get("RT_LOWDIM") else f["observation"].keys()):
                    # RT_LOWDIM (multitask.py): no images in OUT.hdf5; the policy trains from OUT_native
                    imgs = np.stack([cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
                                     for b in f[f"observation/{c}/rgb"][()][:-1]])
                    o.create_dataset(c, data=imgs, compression="gzip", compression_opts=4,
                                     chunks=(1,) + imgs.shape[1:])
                for k in ("perturbations", "step_names", "action_noise", "seed"):
                    d.attrs[k] = f.attrs[k]
                d.attrs["num_samples"] = len(act)
                total += len(act)
        g.attrs["total"] = total
        g.attrs["env_args"] = json.dumps({"env_name": a.task, "type": "robotwin2", "env_kwargs": {
            "task_config": a.task_config, "embodiment": "aloha-agilex", "teacher_dir": os.path.abspath(a.code_dir),
            "action": "qpos14 absolute [l6, lg, r6, rg]: next measured state; commanded target on pushed or noised steps", "frame_every_sim_steps": 15,
            "sim_hz": 250, "perturb": a.perturb, "perturb_share": a.perturb_share,
            "action_noise": a.action_noise}})
    return len(files)


def load_program_cfg(program_dir) -> dict:
    """gap_program.json with $VARS and ~ expanded in its paths."""
    cfg = json.load(open(os.path.join(program_dir, "gap_program.json")))

    def x(v):
        return os.path.expanduser(os.path.expandvars(v)) if isinstance(v, str) else v
    cfg["self_learning"] = {k: x(v) for k, v in cfg["self_learning"].items()}
    if cfg.get("python"):
        cfg["python"] = x(cfg["python"])
        if "$" in cfg["python"]:   # an unset variable: run under this interpreter
            cfg.pop("python")
    return cfg


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "multitask":   # one collect over several tasks (multitask.py)
        import multitask
        return multitask.collect_main(sys.argv[2:])
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("code_dir")
    ap.add_argument("n", type=int)
    ap.add_argument("out")
    ap.add_argument("--seed-start", type=int, required=True)
    ap.add_argument("--action-noise", type=float, default=0.0)
    ap.add_argument("--perturb", action="append", default=[])
    ap.add_argument("--perturb-share", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--gpus", default=None)
    ap.add_argument("--task-config", default="demo_clean")
    ap.add_argument("--max-attempts", type=int, default=None, help="default 3*N")
    ap.add_argument("--check", action="store_true",
                    help="code check: run N episodes from --seed-start (same noise / pushes as a collect), keep "
                         "nothing, print K/N succeeded")
    ap.add_argument("--seeds", default="", help="check: run exactly these scene seeds A,B,.. (in order) instead of "
                                                    "SEED_START..SEED_START+N-1")
    ap.add_argument("--record", type=int, default=0, help="check: record failed episodes (first 50) and the first K")
    ap.add_argument("--record-out", default="", help="check --record: the file (default OUT)")
    ap.add_argument("--_worker", type=int, default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if (a.seeds or a.record) and not a.check:
        raise SystemExit("--seeds / --record are code-check options (--check)")
    if not 0 <= a.record <= 50:
        raise SystemExit("--record must be 0..50")
    if a.seeds:
        a.n = len(check_order(a))
    a.first_k = set(check_order(a)[:a.record]) if a.check else set()
    import code_hooks as th
    for s in a.perturb:
        th.Spec.parse(s)                         # fail fast on a bad spec
    a.code_dir = os.path.abspath(a.code_dir)
    if is_graph_program(a.code_dir):
        # graph programs run under the interpreter named in gap_program.json (RoboTwin env + GaP)
        py = load_program_cfg(a.code_dir).get("python")
        import importlib.util
        if py and importlib.util.find_spec("gap_core") is None and not os.environ.get("GAP_REEXEC"):
            os.environ["GAP_REEXEC"] = "1"
            os.execv(py, [py, os.path.abspath(__file__)] + sys.argv[1:])
    out = os.path.abspath(a.out)
    native = os.path.splitext(out)[0] + "_native"
    os.makedirs(os.path.join(native, "episodes"), exist_ok=True)
    max_att = a.max_attempts or 3 * a.n
    W = max(1, a.workers)
    if a.check:
        max_att = a.n                             # exactly N attempts, seeds S..S+N-1
    if a._worker is not None:
        a.quota = a.n if not a.check else 10 ** 9
        seeds = range(a.seed_start + a._worker, a.seed_start + max_att, W)
        if a.check:
            seeds = check_order(a)[a._worker::W]
        lp = os.path.join(native, f"attempts_w{a._worker}.jsonl")
        if a.check and os.path.exists(lp):        # a relaunched check worker resumes after the seeds it logged
            done = {json.loads(line)["seed"] for line in open(lp)}
            seeds = [s for s in seeds if s not in done]
        run_worker(a, seeds, native, a._worker)
        return
    gpus = a.gpus.split(",") if a.gpus else None
    quota = -(-a.n // W) + 2

    def launch(k):
        env = dict(os.environ)
        if gpus:
            env["CUDA_VISIBLE_DEVICES"] = gpus[k % len(gpus)]
        cmd = [sys.executable, os.path.abspath(__file__)] + sys.argv[1:] + ["--_worker", str(k)]
        if not a.check:
            cmd[cmd.index(str(a.n), 2)] = str(quota)     # per-worker quota (a check runs exactly N seeds)
        return subprocess.Popen(cmd, env=env, stdout=open(os.path.join(native, f"worker{k}.log"), "a"),
                                stderr=subprocess.STDOUT)
    procs = [launch(k) for k in range(W)]
    for k, p in enumerate(procs):
        # a check worker whose GPU context dies (exit 3 on a CUDA fault) is relaunched and resumes, as
        # code_check.py's plan-pass shards are, so a check attempts all N seeds
        tries = 0
        while p.wait() != 0 and a.check and tries < 5:
            tries += 1
            p = launch(k)
    attempts = kept = 0
    import glob
    for lp in glob.glob(os.path.join(native, "attempts_w*.jsonl")):
        for line in open(lp):
            r = json.loads(line)
            attempts += 1
            kept += int(r["success"])
    if a.check:
        recs = [json.loads(line) for lp in glob.glob(os.path.join(native, "attempts_w*.jsonl")) for line in open(lp)]
        fails = {}
        for r in recs:
            if not r["success"]:
                key = ("over_frame_limit" if r.get("over_frame_limit") else
                       (r.get("error") or r.get("graph_error") or "check_success false").split(":")[0])
                fails[key] = fails.get(key, 0) + 1
        # Q = episodes in which a perturbation acted; drawn-but-never-reached ones are reported as missed
        pn = sum(bool(r.get("perturb_acted")) for r in recs)
        pok = sum(bool(r.get("perturb_acted")) and r["success"] for r in recs)
        missed = sum(bool(r.get("perturbed_episode")) and not r.get("perturb_acted") for r in recs)
        acted = {k: sum(int(r.get(k, 0)) for r in recs) for k in ("frames_seen", "noised_frames", "perturbed_frames")}
        acted["pushes_fired"] = sum(int(r.get("fired", 0)) for r in recs)
        if recording(a):
            nrec = merge_check_records(a, native, recs)
            print(f"recorded {nrec} episodes (failed ones, up to 50, and the first {a.record}) -> "
                  f"{os.path.abspath(a.record_out or a.out)}")
        print(f"privileged code check {a.task}: {kept}/{attempts} succeeded; {episodes_line(pok, pn, missed)}")
        print(f"action noise {a.action_noise}: noised frames {acted['noised_frames']}/{acted['frames_seen']}; "
              f"pushes fired {acted['pushes_fired']}, pushed frames {acted['perturbed_frames']}")
        print(json.dumps({"task": a.task, "seed_start": a.seed_start, **({"seeds": check_order(a)} if a.seeds else {}),
                          "n": attempts, "successes": kept,
                          "success": round(kept / max(1, attempts), 4), "failures": fails,
                          "perturbed_attempts": pn, "perturbed_successes": pok, **acted}))
        return
    n = write_robomimic(out, native, a.n, a)
    recs = [json.loads(line) for lp in glob.glob(os.path.join(native, "attempts_w*.jsonl")) for line in open(lp)]
    pn = sum(bool(r.get("perturb_acted")) for r in recs)
    pok = sum(bool(r.get("perturb_acted")) and r["success"] for r in recs)
    missed = sum(bool(r.get("perturbed_episode")) and not r.get("perturb_acted") for r in recs)
    print(f"attempts {attempts} kept {kept} written {n} -> {out}; {episodes_line(pok, pn, missed)}")


if __name__ == "__main__":
    main()
