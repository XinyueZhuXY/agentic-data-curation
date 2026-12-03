"""Demo collection from scripted privileged code (CODE_DIR/program.py) for robosuite-family tasks.

Privileged code interface (an agent writes this; the initial privileged code of robomimic has none, see its README):

    # CODE_DIR/program.py
    def make_program(env):             # env: benchmarks.robosuite_common.rsenv.Env (has .privileged(), .env)
        return Program(...)
    class Program:
        step_names: list[str]          # names of the steps of the privileged code, in program order
        step_name: str                 # the step currently running (read after every act())
        step_object: str | None        # optional: object the current step manipulates (object pushes; without it,
                                       # the free body nearest to the hand is moved)
        def reset(self, obs): ...
        def act(self, obs) -> np.ndarray     # clean command (dataset action space)
        def done(self) -> bool               # optional: the privileged code has finished

Episode i uses scene seed SEED_START + i. Only successful episodes are written (robomimic HDF5 layout plus
step_index, step_names, perturbed, attr perturbations, attr seed).
"""

from __future__ import annotations

import importlib.util
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import h5py
import numpy as np

REPO = Path(__file__).resolve().parents[2]


def load_program(code_dir):
    path = Path(code_dir) / "program.py"
    spec = importlib.util.spec_from_file_location(f"program_{abs(hash(str(path)))}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(Path(code_dir)))
    sys.path.append(str(REPO / "benchmarks" / "robosuite_common"))     # program_utils, if the folder has no copy
    spec.loader.exec_module(mod)
    return mod


def build_program(mod, env):
    """The privileged-code object of a loaded program.py: its make_program(env)."""
    factory = getattr(mod, "make_program", None)
    if factory is None:
        raise AttributeError(f"{mod.__file__} defines no make_program(env)")
    return factory(env)


def _episode(env, program, seed, specs, share, noise):
    from benchmarks.robosuite_common.perturb import Perturber
    rng = np.random.default_rng(seed)
    active = bool(specs) and rng.random() < share
    pert = Perturber(specs, active, rng, noise, track=True)
    obs = env.reset(seed)
    program.reset(obs)
    names = list(getattr(program, "step_names", []))
    rec = {"obs": [], "actions": [], "states": [], "step_index": [], "perturbed": []}
    last = None
    for t in range(env.horizon):
        state = env.get_state()
        a = np.asarray(program.act(obs), dtype=np.float64)
        name = getattr(program, "step_name", "") or ""
        if name not in names:
            names.append(name)
        if name != last:
            pert.step_started(name, object_name=getattr(program, "step_object", None))
            last = name
        executed, pushed = pert.execute(a, env.env, t)
        rec["obs"].append(obs)
        rec["states"].append(state)
        rec["actions"].append(a)
        rec["step_index"].append(names.index(name))
        rec["perturbed"].append(pushed or any(e["t"] == t and e["kind"] == "object" for e in pert.log))
        obs, done, info = env.step(executed)
        if info["success"] or (hasattr(program, "done") and program.done()):
            break
    ok = env.success()
    return ok, rec, names, pert.attrs(), active


def write_episode(g, key, rec, names, pattrs, seed, model_file, success=None):
    """One episode in the robomimic layout (a demo, or a recorded code-check episode data/ep_<seed>)."""
    d = g.create_group(key)
    d.create_dataset("actions", data=np.array(rec["actions"]))
    d.create_dataset("states", data=np.array(rec["states"]))
    d.create_dataset("step_index", data=np.array(rec["step_index"], dtype=np.int32))
    d.create_dataset("perturbed", data=np.array(rec["perturbed"], dtype=bool))
    for k in (rec["obs"][0] if rec.get("obs") else {}):
        d.create_dataset(f"obs/{k}", data=np.stack([o[k] for o in rec["obs"]]))
    d.attrs["num_samples"] = len(rec["actions"])
    d.attrs["seed"] = int(seed)
    d.attrs["step_names"] = json.dumps(names)
    d.attrs["perturbations"] = pattrs
    d.attrs["model_file"] = model_file
    if success is not None:
        d.attrs["success"] = bool(success)
    return d


def record_choice(seeds, record: int) -> set:
    """Privileged code checks with --record K record every failed episode (the first 50 in seed order, see merge_records) and
    the first K episodes: the seeds of the first K."""
    return set(seeds[:max(0, int(record))])


def merge_records(parts, out, seeds, record: int, max_failed: int = 50) -> int:
    """checks/JOB/check.hdf5: data/ep_<seed> of the first `max_failed` failed episodes (seed order) and the first
    `record` episodes, from the workers' part files (each holding its failed and first-K episodes)."""
    order = {s: i for i, s in enumerate(seeds)}
    first = record_choice(seeds, record)
    have = []
    for p in parts:
        with h5py.File(p, "r") as fi:
            for k in fi.get("data", {}):
                if k.startswith("ep_"):
                    have.append((order.get(int(fi["data"][k].attrs["seed"]), 10 ** 9), k, p,
                                 bool(fi["data"][k].attrs.get("success", False))))
    have.sort()
    failed = [h for h in have if not h[3]][:max_failed]
    keep = {h[1] for h in failed} | {h[1] for h in have if int(h[1][3:]) in first}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out, "w") as fo:
        g = fo.create_group("data")
        for _, k, p, _ in have:
            if k in keep:
                with h5py.File(p, "r") as fi:
                    fi.copy(fi["data"][k], g, k)
    return len(keep)


def _worker(job):
    bench_mod, task, code_dir, seeds, specs_txt, share, noise, obs_mode, out = job[:9]
    rec_first = job[9] if len(job) > 9 else None   # check --record: the first-K seeds (failed ones are kept anyway)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    sys.path.insert(0, str(REPO))
    import importlib
    from benchmarks.robosuite_common.perturb import Spec
    env = importlib.import_module(bench_mod).make_env(task, obs=obs_mode)
    program = build_program(load_program(code_dir), env)
    specs = [Spec.parse(s) for s in specs_txt]
    kept, attempts, perturbed_ok, perturbed_n, missed = 0, 0, 0, 0, 0
    with h5py.File(out, "w") as f:
        g = f.create_group("data")
        for seed in seeds:
            ok, rec, names, pattrs, active = _episode(env, program, seed, specs, share, noise)
            attempts += 1
            fired = bool(active) and any(rec["perturbed"])   # the perturbation acted (its step was reached)
            perturbed_n += fired
            perturbed_ok += fired and ok
            missed += bool(active) and not fired
            mf = env.env.sim.model.get_xml() if hasattr(env.env.sim.model, "get_xml") else ""
            if rec_first is not None:   # a recorded privileged code check: failed and first-K episodes, nothing else
                if not ok or seed in rec_first:
                    write_episode(g, f"ep_{seed}", rec, names, pattrs, seed, mf, success=ok)
                kept += bool(ok)
                continue
            if not ok:
                continue
            write_episode(g, f"demo_{kept}", rec, names, pattrs, seed, mf)
            kept += 1
    return {"attempts": attempts, "kept": kept, "perturbed": perturbed_n, "perturbed_ok": perturbed_ok,
            "perturb_missed": missed, "file": out}


def merge_parts(parts, out, env_args, extra_attrs):
    n, total = 0, 0
    with h5py.File(out, "w") as fo:
        g = fo.create_group("data")
        for p in parts:
            with h5py.File(p, "r") as fi:
                for k in sorted(fi["data"], key=lambda s: int(s.split("_")[-1])):
                    fi.copy(fi["data"][k], g, f"demo_{n}")
                    total += int(fi["data"][k].attrs["num_samples"])
                    n += 1
            os.remove(p)
        g.attrs["env_args"] = json.dumps(env_args)
        g.attrs["total"] = total
        for k, v in extra_attrs.items():
            g.attrs[k] = v
    return n, total


def collect(bench_mod, env_args, task, code_dir, n, out, seed_start, specs, share, noise, workers,
            obs_mode="lowdim", check=False, seeds=None, record=0, record_out=None):
    """seeds: run exactly these scene seeds (privileged code check --seeds) instead of seed_start, seed_start + 1, ...;
    record / record_out: a recorded privileged code check (--record K: failed episodes and the first K -> record_out)."""
    seeds = list(seeds) if seeds else list(range(seed_start, seed_start + n))
    n = len(seeds)
    recording = bool(check and record_out)
    W = max(1, min(workers, n))
    tmp = Path(str(record_out if recording else out) + ".parts")
    tmp.mkdir(parents=True, exist_ok=True)
    first = record_choice(seeds, record) if recording else None
    jobs = [(bench_mod, task, str(code_dir), seeds[i::W], specs, share, noise, obs_mode, str(tmp / f"p{i}.hdf5"))
            + ((first,) if recording else ()) for i in range(W)]
    t0 = time.time()
    with mp.get_context("spawn").Pool(W) as pool:
        res = pool.map(_worker, jobs)
    attempts = sum(r["attempts"] for r in res)
    kept_eps = sum(r["kept"] for r in res)
    from benchmarks.robosuite_common.perturb import episodes_line
    pline = episodes_line(sum(r["perturbed_ok"] for r in res), sum(r["perturbed"] for r in res),
                          sum(r["perturb_missed"] for r in res))
    if check:
        if recording:
            nrec = merge_records([r["file"] for r in res], record_out, seeds, record)
            print(f"recorded {nrec} episodes (failed, up to 50, and the first {record}) -> {record_out}")
        for r in res:
            os.remove(r["file"])
        tmp.rmdir()
        print(f"privileged code check {task}: {kept_eps}/{attempts} succeeded; {pline}")
        return
    kept, total = merge_parts([r["file"] for r in res], out, env_args,
                              {"seed": seed_start, "num_samples": 0, "teacher": str(code_dir),
                               "action_noise": noise, "perturb": json.dumps(specs), "perturb_share": share})
    with h5py.File(out, "a") as f:
        f["data"].attrs["num_samples"] = total
    tmp.rmdir()
    print(f"attempts {attempts} kept {kept} ({total} samples, {(time.time() - t0) / 60:.1f} min); "
          f"{pline}")
