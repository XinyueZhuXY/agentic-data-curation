"""Demo collection from GaP graph privileged code (CODE_DIR/workflow/workflow.json) for robosuite-family tasks.

A graph privileged code folder:

    CODE_DIR/workflow/          the GaP workflow (workflow.json, scripts/, checkpoints/ ...)
    CODE_DIR/skills/            optional: skill bundles the workflow uses (CODE_DIR is then a GaP registry root)
    CODE_DIR/gap_program.json   optional: {"skill_registries": [extra registry roots, searched after CODE_DIR],
                                              "step_objects": {"<node or subgraph name>": "<body name>"},
                                              "self_learning": {"task": TASK_JSON, "profile": "vision"},
                                              "sys_path": [paths put first on the import path, e.g. a GaP copy],
                                              "env": {"NAME": "value"}}   (both applied in every worker before GaP loads;
                                                                           paths may use environment variables)

Vision graphs (`self_learning` set): the graph runs in the environment, camera view and tool set it was authored in
(the sim_adapters backend for TASK_JSON, a task file relative to sim_adapters/tasks/ or to the program folder: env
built from the benchmark's env_args, calibrated RGB-D cameras, vision tool filter), exactly as
`python -m sim_adapters.rollout` runs it. That env is state-identical to the benchmark's. Recorded observations still come from the lockstep benchmark Env.

The graph runs through GaP's robosuite connector, or the connector of the benchmark's robot (`Env.gap_connector`,
benchmarks/gap_common), on the benchmark's own environment (`make_env(task)`), seeded
exactly like the scripted privileged code (scene seed SEED_START + i; the connector seeds numpy/random and resets).
Every control step records the robomimic observation the benchmark's Env reports (what eval.py feeds a policy:
a second Env stepped in lockstep with the same commands, observed the way eval.py observes), the flat sim state and
the command the graph sent. The episode ends at the first successful step (like the
scripted collector and the official demos) or when the graph finishes. Only successful episodes are written.

Benchmarks whose Env is history-dependent (LIBERO: a reused env re-randomizes its fixtures) set
`FRESH_ENV_PER_EPISODE = True` in their env module: the recording Env is then built anew for every episode. A
module may also define `record_obs(obs) -> {key: array}` (the per-step arrays written under obs/, e.g. LIBERO's
official layout: agentview_rgb / eye_in_hand_rgb stored upside down, ee_states, gripper_states), and
`GRAPH_OBS = "image"` (the recording Env renders the policy's camera images live; LIBERO: they are exactly the
frames eval.py feeds a policy, so no re-render from states is needed). An Env may define `episode_attrs() -> {name:
value}` (extra attributes of each demonstration) and `perturber(specs, active, rng, noise)` (noise and pushes for its
own action layout).

Privileged code steps are GaP nodes: `step_names` holds the full node ids (`<subgraph>.<node>`) in the order they first
ran, `step_index` the node running at each step (the innermost node that started last and has not finished).
`--perturb STEP:...` matches a node id, its node name, or its subgraph name. `--action-noise` / `--perturb` are
applied between the graph and the simulator; the recorded action is always the graph's own command. Hand pushes
are closed-loop on the measured hand (perturb.py, track mode); an object push moves the step's `step_objects` body
or, for a step with none, the free body nearest to the hand.

"""

from __future__ import annotations

import argparse
import importlib
import json
import multiprocessing as mp
import os
import random
import sys
import time
from pathlib import Path

import h5py
import numpy as np

REPO = Path(__file__).resolve().parents[2]
NO_NODE = "(no node)"


class _EpisodeOver(Exception):
    """Raised into the graph once the episode has ended (success); the graph's remaining steps are not run."""


class _StepGate:
    """The robosuite env as the connector sees it: every step goes through here, gets perturbed/noised, recorded,
    and ends the episode on success. Everything else is the raw env."""

    def __init__(self, raw, on_step):
        object.__setattr__(self, "_raw", raw)
        object.__setattr__(self, "_on_step", on_step)

    def step(self, action):
        return self._on_step(action)

    def __getattr__(self, name):
        return getattr(self._raw, name)

    def __setattr__(self, name, value):
        setattr(self._raw, name, value)


class _NodeTracker:
    """Which GaP node is running: wraps DagTrace.start_node/end_node (class level, this process only)."""

    def __init__(self):
        from gap.runtime import tracing
        self.running: list[str] = []
        self.listener = None
        cls = tracing.DagTrace
        if not getattr(cls, "_fx_tracked", False):
            start, end = cls.start_node, cls.end_node

            def start_node(trace, name, *a, **k):
                _TRACKER.running.append(name)
                if _TRACKER.listener:
                    _TRACKER.listener(name)
                return start(trace, name, *a, **k)

            def end_node(trace, name, *a, **k):
                if name in _TRACKER.running:
                    _TRACKER.running.reverse()
                    _TRACKER.running.remove(name)
                    _TRACKER.running.reverse()
                return end(trace, name, *a, **k)

            cls.start_node, cls.end_node, cls._fx_tracked = start_node, end_node, True
        self.top: list[str] = []          # the subgraph nodes running, outermost (a top-level node) first
        self.top_listener = None
        try:
            from gap.runtime.executor import WorkflowExecutor as wx
        except ImportError:
            wx = None
        if wx is not None and hasattr(wx, "_run_subgraph") and not getattr(wx, "_fx_top_tracked", False):
            run_sub = wx._run_subgraph

            def _run_subgraph(ex, node_name, *a, **k):
                if not _TRACKER.top and _TRACKER.top_listener:
                    _TRACKER.top_listener(node_name)
                _TRACKER.top.append(node_name)
                try:
                    return run_sub(ex, node_name, *a, **k)
                finally:
                    _TRACKER.top.pop()

            wx._run_subgraph, wx._fx_top_tracked = _run_subgraph, True

    def current(self) -> str:
        return self.running[-1] if self.running else NO_NODE

    def top_node(self) -> str:
        return self.top[0] if self.top else NO_NODE


_TRACKER: _NodeTracker | None = None
_REC = dict          # obs -> the arrays recorded under obs/ (the env module's record_obs, if it has one)


class _SLEnv:
    """The graph's env for a program with a task file (vision, or privileged = raw env without cameras): the sim_adapters
    backend's raw robosuite env with the benchmark Env's
    small interface (get_state, success, horizon, t)."""

    def __init__(self, cfg: dict, horizon: int):
        from sim_adapters import profiles, site
        from sim_adapters.backends.base import load_backend
        from sim_adapters.spec import load_task_spec
        site.install_sys_path()
        task = load_task_spec(cfg["task"])
        profiles.configure_task_profile(task, profiles.run_profile(cfg.get("profile", "vision")))
        self.profiles, self.task = profiles, task
        self.backend = load_backend(task)
        self.cameras = profiles.cameras(task, "agentview")
        w, h = profiles.camera_size(task, 512, 512)
        gpu = int(cfg.get("render_gpu", 0))
        self.vision = profiles.uses_cameras(task)   # vision and hybrid: the camera view; privileged: raw env (harness)
        # ... unless the task gives the privileged graph the vision cameras too (environment.privileged_cameras): then
        # it runs in the camera view like a vision graph, plus the read-only sim.* tools the privileged profile allows
        if not self.vision and hasattr(profiles, "has_cameras") and profiles.has_cameras(task):
            self.vision = True
        self.env = self.backend.make_env(render=self.vision, camera=self.cameras[0], width=w, height=h, render_gpu=gpu)
        self.horizon, self.t = int(horizon), 0

    def get_state(self):
        return np.array(self.env.sim.get_state().flatten())

    def success(self) -> bool:
        return bool(self.backend.success(self.env))


def _path(p) -> Path:
    """A path from gap_program.json: environment variables and ~ expanded."""
    return Path(os.path.expandvars(str(p))).expanduser()


def _registries(code_dir: Path) -> list[str]:
    roots = [str(code_dir)] if ((code_dir / "skills").is_dir() or (code_dir / "tools").is_dir()) else []
    cfg = code_dir / "gap_program.json"
    if cfg.exists():
        roots += [str(_path(p)) for p in json.load(open(cfg)).get("skill_registries", [])]
    return roots


def _step_objects(code_dir: Path) -> dict:
    cfg = code_dir / "gap_program.json"
    return json.load(open(cfg)).get("step_objects", {}) if cfg.exists() else {}


def _self_learning(code_dir: Path) -> dict | None:
    cfg = code_dir / "gap_program.json"
    return json.load(open(cfg)).get("self_learning") if cfg.exists() else None


def _aliases(node: str) -> tuple[str, ...]:
    parts = node.split(".")
    return tuple(dict.fromkeys([parts[-1], parts[0]] if len(parts) > 1 else []))


def _episode(env, obs_env, code_dir: Path, seed, specs, share, noise, trace_root: Path):
    """env runs the graph (nothing else touches its observables); obs_env, a second benchmark Env, is stepped in
    lockstep with the same executed commands and gives the recorded observations, exactly as eval.py observes a
    policy (Env.reset(seed), Env.step -> forced observation). The two simulators are checked to stay identical."""
    import gap
    from benchmarks.robosuite_common.perturb import Perturber

    rng = np.random.default_rng(seed)
    active = bool(specs) and rng.random() < share
    if hasattr(env, "perturber"):
        pert = env.perturber(specs, active, rng, noise)
    else:
        pert = Perturber(specs, active, rng, noise, track=True)   # robosuite OSC: closed-loop hand pushes
    objects = _step_objects(code_dir)
    raw = env.env
    rec = {"obs": [], "actions": [], "states": [], "step_index": [], "perturbed": [], "rewards": [], "dones": []}
    names: list[str] = []
    st = {"t": 0, "over": False, "limit": env.horizon}

    def node_started(name):
        if not st["over"]:
            obj = objects.get(name) or next((objects[a] for a in _aliases(name) if a in objects), None)
            pert.step_started(name, _aliases(name), object_name=obj)

    def on_step(action):
        if st["over"]:
            raise _EpisodeOver("episode already succeeded")
        if st["t"] >= st["limit"]:
            raise _EpisodeOver(f"benchmark horizon {env.horizon} exhausted")
        a = np.asarray(action, dtype=np.float64).copy()
        node = _TRACKER.current()
        if node not in names:
            names.append(node)
        rec["states"].append(env.get_state())
        if not np.array_equal(obs_env.get_state(), rec["states"][-1]):
            raise RuntimeError(f"observation env diverged from the graph's env at step {st['t']}")
        rec["obs"].append(_REC(st["obs"]))
        rec["actions"].append(a)
        rec["step_index"].append(names.index(node))
        executed, pushed = pert.execute(a, raw, st["t"])
        moved = any(e["t"] == st["t"] and e["kind"] == "object" for e in pert.log)
        rec["perturbed"].append(pushed or moved)
        if moved:   # an object push edits the graph env's state: give the observation env the same state
            obs_env.env.sim.set_state_from_flattened(raw.sim.get_state().flatten())
            obs_env.env.sim.forward()
        out = raw.step(executed)
        st["obs"] = obs_env.step(executed)[0]
        st["t"] += 1
        env.t = st["t"]
        if env.success():
            st["over"] = True
        rec["rewards"].append(float(out[1]))
        rec["dones"].append(int(st["over"]))   # as in the official MimicGen/robomimic files: 1 at the success step
        return out

    gate = _StepGate(raw, on_step)
    own_connector = hasattr(env, "gap_connector")   # the benchmark's robot has its own connector (benchmarks/gap_common)
    if isinstance(env, _SLEnv):   # vision privileged code: the harness's own camera view, connector and tool filter
        np.random.seed(int(seed))
        random.seed(int(seed))
        if env.vision:
            view, _ = env.backend._camera_env(gate, int(seed), {"horizon": env.horizon, "video_stride": 1},
                                              env.cameras)
            cams = env.cameras
        else:   # privileged profile: the graph sees the raw env, as harness/backends/robosuite/common/backend.py runs it
            view, cams = gate, []
        from gap.connector import robosuite as gap_robosuite
        connector = gap_robosuite(view, task_completed=env.backend.success,
                                  task_flags=lambda _view: env.backend.task_flags(env.env),
                                  condition_definitions={}, cameras=cams, seed=int(seed),
                                  max_steps=env.horizon)
        allowed = env.backend.tool_allowed()
        if allowed is not None:
            env.profiles.filter_connector_tools(connector, allowed)
        skills = [str(p) for p in env.profiles.skill_paths(env.task)] or None
    elif own_connector:
        connector = env.gap_connector(gate, int(seed))
        skills = _registries(code_dir) or None
    else:
        from gap.connector import robosuite as gap_robosuite
        connector = gap_robosuite(gate, task_completed=lambda _e: env.success(), task_flags=None,
                                  condition_definitions={}, cameras=[], seed=int(seed),
                                  max_steps=env.horizon + 1)
        from sim_adapters import profiles
        profiles.filter_connector_tools(connector, profiles.readonly_tool_allowed)   # simulator tools only read
        skills = _registries(code_dir) or None
    connector.reset()   # seeds numpy + random with `seed`, then resets the env: the scene of Env.reset(seed)
    if not own_connector and (not isinstance(env, _SLEnv) or env.profiles.profile_name(env.task) != "vision"):
        from sim_adapters.backends.robosuite.common.privileged import install   # the shared privileged tools
        install(connector, raw, env.success, lambda: st["t"])
    env.t = 0
    st["obs"] = obs_env.reset(int(seed))
    if not np.array_equal(obs_env.get_state(), env.get_state()):
        raise RuntimeError(f"seed {seed}: the connector's reset and Env.reset differ")
    _TRACKER.listener = node_started
    _TRACKER.running.clear()
    trace_dir = trace_root / f"seed_{seed}"
    try:
        result = gap.execute(code_dir / "workflow", connector, trace_dir=trace_dir, checkpoints="warn",
                             skills=skills)
        err = None if result.error is None else f"{type(result.error).__name__}: {result.error}"
    except _EpisodeOver:
        err = None
    finally:
        _TRACKER.listener = None
        _TRACKER.top_listener = None
        # GaP traces keep every perception image (~100 MB per vision-graph episode); nothing here reads them.
        # Drop the image assets once the episode ends (KEEP_TRACE_IMAGES=1 keeps them).
        if trace_dir.is_dir() and os.environ.get("KEEP_TRACE_IMAGES") != "1":
            for f in trace_dir.rglob("*"):
                if f.suffix in (".png", ".npy", ".npz") and f.is_file():
                    f.unlink(missing_ok=True)
    ok = env.success()
    info = {"seed": int(seed), "success": bool(ok), "steps": st["t"],
            "error": None if ok else (err or "graph ended without success")[:300],
            **(obs_env.episode_info() if hasattr(obs_env, "episode_info") else {})}
    return ok, rec, names, pert.attrs(), active, info


def _worker(job):
    """Pool entry: any error is re-raised as a plain RuntimeError with its traceback text (exceptions defined by the
    adapters cannot be unpickled in the parent, which would hang the pool)."""
    try:
        return _worker_body(job)
    except BaseException:  # noqa: BLE001
        import traceback
        raise RuntimeError("graph_collect worker failed:\n" + traceback.format_exc()[-6000:]) from None


def _worker_body(job):
    global _TRACKER
    bench_mod, task, code_dir, seeds, specs_txt, share, noise, obs_mode, out, trace_root = job[:10]
    rec_first, check = job[10:12]   # check --record: the first-K seeds (failed ones are kept anyway)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    sys.path.insert(0, str(REPO))
    cfg_file = Path(code_dir) / "gap_program.json"
    cfg = json.load(open(cfg_file)) if cfg_file.exists() else {}
    import importlib
    harness = getattr(importlib.import_module(bench_mod), "graph_harness", None)
    if harness:   # the benchmark fixes how its graphs run (vision rows): the folder's own settings are ignored
        cfg = harness(task)
    for entry in reversed(cfg.get("sys_path", [])):
        sys.path.insert(0, str(_path(entry)))
    os.environ.update({k: os.path.expandvars(str(v)) for k, v in (cfg.get("env") or {}).items()})
    import importlib
    import logging
    logging.disable(logging.WARNING)
    from benchmarks.robosuite_common.perturb import Spec
    global _REC
    _TRACKER = _NodeTracker()
    mod = importlib.import_module(bench_mod)
    fresh = bool(getattr(mod, "FRESH_ENV_PER_EPISODE", False))
    _REC = getattr(mod, "record_obs", dict)
    obs_env = mod.make_env(task, obs=obs_mode)
    sl_cfg = cfg.get("self_learning") if harness else _self_learning(Path(code_dir))
    if sl_cfg and (Path(code_dir) / _path(sl_cfg["task"])).is_file():   # a task file inside the program folder
        sl_cfg = {**sl_cfg, "task": str(Path(code_dir) / sl_cfg["task"])}
    env = (_SLEnv(sl_cfg, obs_env.horizon) if sl_cfg else mod.make_env(task, obs=obs_mode))
    specs = [Spec.parse(s) for s in specs_txt]
    kept, attempts, perturbed_ok, perturbed_n, rows, missed = 0, 0, 0, 0, [], 0
    with h5py.File(out, "w") as f:
        g = f.create_group("data")
        for i, seed in enumerate(seeds):
            if fresh and i:   # a newly built recording Env for every episode (the eval protocol's scene of the seed)
                obs_env.close()
                obs_env = mod.make_env(task, obs=obs_mode)
                if not sl_cfg:
                    env.close()
                    env = mod.make_env(task, obs=obs_mode)
            if check and hasattr(obs_env, "scene_valid"):   # a start scene no program can be judged on
                obs_env.reset(int(seed))
                if not obs_env.scene_valid():
                    rows.append({"seed": int(seed), "excluded": True})
                    continue
            ok, rec, names, pattrs, active, info = _episode(env, obs_env, Path(code_dir), seed, specs, share, noise,
                                                            Path(trace_root))
            rows.append(info)
            attempts += 1
            fired = bool(active) and any(rec["perturbed"])   # the push really happened (the step was reached)
            perturbed_n += fired
            perturbed_ok += fired and ok
            missed += bool(active) and not fired
            if rec_first is not None:   # a recorded privileged code check: failed and first-K episodes, nothing else
                kept += bool(ok and rec["actions"])
                if rec["actions"] and (not ok or seed in rec_first):
                    d = g.create_group(f"ep_{seed}")
                    d.attrs["success"] = bool(ok)
                else:
                    continue
            elif not ok or not rec["actions"]:
                continue
            else:
                d = g.create_group(f"demo_{kept}")
                kept += 1
            d.create_dataset("actions", data=np.array(rec["actions"]))
            d.create_dataset("states", data=np.array(rec["states"]))
            d.create_dataset("step_index", data=np.array(rec["step_index"], dtype=np.int32))
            d.create_dataset("perturbed", data=np.array(rec["perturbed"], dtype=bool))
            d.create_dataset("rewards", data=np.array(rec["rewards"], dtype=np.float64))
            d.create_dataset("dones", data=np.array(rec["dones"], dtype=np.int64))
            for k in rec["obs"][0]:
                arr = np.stack([o[k] for o in rec["obs"]])
                img = arr.dtype == np.uint8 and arr.ndim == 4
                d.create_dataset(f"obs/{k}", data=arr, **({"chunks": (1, *arr.shape[1:]), "compression": "lzf"} if img else {}))
            d.attrs["num_samples"] = len(rec["actions"])
            d.attrs["seed"] = int(seed)
            d.attrs["step_names"] = json.dumps(names)
            d.attrs["perturbations"] = pattrs
            d.attrs["model_file"] = obs_env.env.sim.model.get_xml() if hasattr(obs_env.env.sim.model, "get_xml") else ""
            for k, v in (obs_env.episode_attrs() if hasattr(obs_env, "episode_attrs") else {}).items():
                d.attrs[k] = v
    return {"attempts": attempts, "kept": kept, "perturbed": perturbed_n, "perturbed_ok": perturbed_ok,
            "perturb_missed": missed, "file": out, "episodes": rows}


def _rm_traces(trace_root: Path) -> None:
    import shutil
    if trace_root.exists():   # traces copy the graph's files, which may be read-only
        for d in [trace_root, *trace_root.rglob("*")]:
            if not d.is_symlink():
                os.chmod(d, 0o755 if d.is_dir() else 0o644)
    shutil.rmtree(trace_root, ignore_errors=True)


def collect(bench_mod, env_args, task, code_dir, n, out, seed_start, specs, share, noise, workers,
            obs_mode="lowdim", check=False, seeds=None, extra_attrs=None, record=0, record_out=None):
    """Run the graph on N scenes (seeds SEED_START + i, or `seeds`) in `workers` processes; write the successes
    (code checks: write nothing, or with record_out the failed and the first `record` episodes as data/ep_<seed>).
    A code check leaves out the start scenes that the Env's `scene_valid()` refuses, as the evaluation does, and runs the
    scenes after its last one instead (none for `seeds`)."""
    from benchmarks.robosuite_common.scripted_collect import merge_parts
    import importlib
    sys.path.insert(0, str(REPO))
    if obs_mode != "lowdim" and obs_mode != getattr(importlib.import_module(bench_mod), "GRAPH_OBS", "lowdim"):
        raise SystemExit("graph privileged code collect low-dim data (render images from the stored states afterwards)")
    code_dir = Path(code_dir).resolve()
    listed = bool(seeds)
    seeds = list(seeds) if seeds else list(range(seed_start, seed_start + n))
    W = max(1, min(workers, len(seeds)))
    tmp = Path(str(out) + ".parts")
    tmp.mkdir(parents=True, exist_ok=True)
    trace_root = tmp / "traces"
    from benchmarks.robosuite_common.scripted_collect import merge_records, record_choice
    recording = bool(check and record_out)
    first = record_choice(seeds, record) if recording else None

    def run(seeds, part="p"):
        jobs = [(bench_mod, task, str(code_dir), c, specs, share, noise, obs_mode, str(tmp / f"{part}{i}.hdf5"),
                 str(trace_root), first, check) for i in range(W) if (c := seeds[i::W])]
        with mp.get_context("spawn").Pool(len(jobs)) as pool:
            return pool.map(_worker, jobs)
    t0 = time.time()
    res = run(seeds)
    excluded = [e["seed"] for r in res for e in r["episodes"] if e.get("excluded")]
    missing = 0 if listed else len(excluded)
    while missing:   # the next scenes take the places of the ones left out
        spare = list(range(seeds[-1] + 1, seeds[-1] + 1 + missing))
        seeds += spare
        if recording:
            first -= set(excluded)
            first |= set(spare[:max(0, record - len(first))])
        more = run(spare, f"r{spare[0]}_")
        new = [e["seed"] for r in more for e in r["episodes"] if e.get("excluded")]
        res, excluded, missing = res + more, excluded + new, len(new)
    import shutil
    _rm_traces(trace_root)
    attempts = sum(r["attempts"] for r in res)
    kept_eps = sum(r["kept"] for r in res)
    pn, pok = sum(r["perturbed"] for r in res), sum(r["perturbed_ok"] for r in res)
    pmiss = sum(r.get("perturb_missed", 0) for r in res)
    from benchmarks.robosuite_common.perturb import episodes_line
    pline = episodes_line(pok, pn, pmiss)
    episodes = sorted((e for r in res for e in r["episodes"] if not e.get("excluded")), key=lambda e: e["seed"])
    with open(str(out) + ".episodes.json", "w") as f:
        json.dump(episodes, f, indent=0)
    summary = getattr(importlib.import_module(bench_mod), "episodes_summary", None)
    notes = [summary(episodes)] if summary else []   # beside the success, e.g. how many episodes drove the mobile base
    if excluded:
        notes.append(f"start scenes left out: {len(excluded)} (seeds {', '.join(map(str, sorted(excluded)))})")
    if notes:
        print(f"summary: {'; '.join(notes)}")
    if check:
        if recording:
            order = sorted(first) + [s for s in seeds if s not in first] if excluded else seeds
            nrec = merge_records([r["file"] for r in res], record_out, order, record)
            print(f"recorded {nrec} episodes (failed, up to 50, and the first {record}) -> {record_out}")
        for r in res:
            os.remove(r["file"])
        tmp.rmdir()
        fails = [e for e in episodes if not e["success"]]
        print(f"privileged code check {task}: {kept_eps}/{attempts} succeeded; {pline}")
        for e in fails[:20]:
            print(f"  failed seed {e['seed']}: {e['steps']} steps; {e['error']}")
        return
    kept, total = merge_parts([r["file"] for r in res], out, env_args,
                              {"seed": seed_start, "num_samples": 0, "teacher": str(code_dir),
                               "teacher_kind": "gap_graph", "action_noise": noise, "perturb": json.dumps(specs),
                               "perturb_share": share, **(extra_attrs or {})})
    with h5py.File(out, "a") as f:
        f["data"].attrs["num_samples"] = total
    tmp.rmdir()
    print(f"attempts {attempts} kept {kept} ({total} samples, {(time.time() - t0) / 60:.1f} min); "
          f"{pline}")


def main(bench: str, doc: str, argv=None):
    """The command line of a benchmark that collects from GaP graphs only (its collect.py gives its name and help text)."""
    import subprocess
    from benchmarks.robosuite_common import perturb
    from benchmarks.robosuite_common.rsenv import load_task_meta
    module = f"benchmarks.{bench}.env"
    env = importlib.import_module(module)
    p = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("task", choices=sorted(env.HORIZONS))
    p.add_argument("code_dir")
    p.add_argument("n", type=int)
    p.add_argument("out")
    p.add_argument("--seed-start", type=int, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--obs", default="lowdim", choices=["lowdim", "image"],
                   help="lowdim: states + low-dim obs. image: the same, then camera images rendered from the stored "
                        "states (render_images.py)")
    p.add_argument("--cameras", nargs="+", default=None, help="image cameras (default: the policy's cameras)")
    p.add_argument("--size", type=int, default=getattr(env, "IMAGE_SIZE", 224), help="image size (with --obs image)")
    p.add_argument("--check", action="store_true", help="program check: N attempts, report success, write nothing")
    perturb.add_args(p)
    perturb.add_check_args(p)
    a = p.parse_args(argv)
    for s in a.perturb:
        perturb.Spec.parse(s)
    image = a.obs == "image" and not a.check
    out = a.out + ".lowdim.hdf5" if image else a.out
    collect(module, load_task_meta(REPO / "benchmarks" / bench, a.task), a.task, a.code_dir, a.n, out, a.seed_start,
            a.perturb, a.perturb_share, a.action_noise, a.workers, check=a.check,
            **(perturb.check_kwargs(a, a.out) if a.check else {}))
    if image:
        subprocess.run([sys.executable, "-m", "benchmarks.robosuite_common.render_images", "--bench", bench, "--task", a.task,
                        "--src", out, "--out", a.out, "--size", str(a.size), "--workers", str(a.workers),
                        "--cameras", *(a.cameras or env.CAMERAS[a.task])], cwd=REPO, check=True)
        os.remove(out)
