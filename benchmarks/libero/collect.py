#!/usr/bin/env python
"""Collect LIBERO-10 demos from GaP privileged code, or check them.

    python -m benchmarks.libero.collect libero_10 PROGRAM_DIR N OUT.hdf5 --seed-start S [--action-noise SIGMA]
        [--perturb SPEC ...] [--perturb-share P] [--workers W] [--tasks K,..] [--keep-tasks K,..]
    python -m benchmarks.libero.collect libero_10/K TASK_PROGRAM_DIR N OUT.hdf5 --seed-start S [same flags]
    python -m benchmarks.libero.collect libero_10[/K] PROGRAM_DIR --check N --seed-start S [same flags]   # nothing kept
        [--seeds A,B,..] [--record K --record-out FILE]

A multi-task program folder holds t0/ .. t9/, one GaP graph per task (tK/workflow/workflow.json). With task
`libero_10` every task present gets its share of N in the official per-task proportions (libero10_counts.json; one
task present = all N), collected from scenes S + K * 5,000, S + K * 5,000 + 1, ...; the per-task files are merged
into OUT (demos ordered by task, attrs task_id and language). --tasks K,.. collects only these of the present tasks
(N split over them, as a folder holding only them would); --keep-tasks K,.. splits N over the present tasks as usual
and collects only these tasks' shares (the same scenes per kept task as a collect of every task). With `libero_10/K`
the folder is one task's program.

Each graph runs in the vision profile of sim_adapters (env.py graph_harness, benchmarks/robosuite_common/
graph_collect.py) on LIBERO's placement sampler scene of the seed (never the official init states); 10 settle steps,
at most 520 steps. Recovery demos (benchmarks/robosuite_common/perturb.py): --action-noise (clean command recorded),
--perturb STEP:hand:MM[:DIR[:STEPS]] (OSC delta push, closed loop on the measured hand), --perturb STEP:object:MM[:DIR]
(the step's object, or the free body nearest to the hand), --perturb-share P. Checks: --seeds A,B,.. runs exactly
those scenes (with `libero_10`, each seed goes to the task whose block S + K * 5,000 ... holds it); --record K
--record-out FILE writes the failed episodes (up to 50) and the first K as data/ep_<seed> to FILE.

Output: only successes, in the official LIBERO HDF5 layout: data/demo_i/{actions (T,7), states (T, flattened MuJoCo
sim state), obs/{agentview_rgb, eye_in_hand_rgb} (T,256,256,3, stored upside down like the official files),
obs/{ee_states (T,6), gripper_states (T,2)}, step_index (T,), perturbed (T,)}, attrs num_samples, seed, step_names
(JSON), perturbations (JSON), model_file (XML); data attrs env_args, problem_info (language_instruction),
macros_image_convention "opengl". Prints `attempts A kept K` (collect) or `check ...: K/A succeeded` (check), and
`perturbed episodes completed P/Q`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SUITE = "libero_10"
TASK_SEED_STRIDE = 5_000      # multi-task collect: task k draws its scenes from SEED_START + k * 5,000
RESERVED = [(2_000_000, 2_000_500, "the official init states' recorded seeds"),
            (7_300_000, 7_302_000, "the held-out scenes")]


def multi_programs(td: Path) -> dict[int, Path]:
    """Subfolders t0..t9 of a multi-task program folder (only the tasks present are collected / checked)."""
    return {k: td / f"t{k}" for k in range(10) if (td / f"t{k}").is_dir()}


def split_counts(n: int, tasks: list[int]) -> dict[int, int]:
    """N demos over the given tasks in proportion to the official per-task counts (largest remainder)."""
    want = {t["task_id"]: t["episodes"] for t in json.loads((HERE / "libero10_counts.json").read_text())[SUITE]}
    tot = sum(want[k] for k in tasks)
    raw = {k: n * want[k] / tot for k in tasks}
    out = {k: int(v) for k, v in raw.items()}
    for k in sorted(tasks, key=lambda k: -(raw[k] - out[k]))[: n - sum(out.values())]:
        out[k] += 1
    return out


def collect_multi(a) -> None:
    import h5py
    td = Path(a.program_dir).resolve()
    programs = multi_programs(td)
    for flag in ("tasks", "keep_tasks"):
        want = [int(x) for x in (getattr(a, flag) or "").split(",") if x.strip()]
        if [k for k in want if k not in programs]:
            raise SystemExit(f"{td}: --{flag.replace('_', '-')} {want}: not all of these tasks are present")
        setattr(a, flag, want)
    if a.tasks:
        programs = {k: d for k, d in programs.items() if k in a.tasks}
    bad = [f"t{k}" for k, d in programs.items() if not (d / "workflow" / "workflow.json").exists()]
    if bad:
        raise SystemExit(f"{td}: {', '.join(bad)} must hold a GaP graph (workflow/workflow.json)")
    listed = [int(x) for x in a.seeds.split(",") if x.strip()] if a.check else []
    by_task: dict[int, list] = {}
    for s in listed:   # --seeds: each seed belongs to the task whose block holds it (SEED_START + k*5000 ...)
        k = (s - a.seed_start) // TASK_SEED_STRIDE
        if k not in programs:
            raise SystemExit(f"seed {s} is in no present task's block (task k: {a.seed_start} + k*{TASK_SEED_STRIDE} ...)")
        by_task.setdefault(k, []).append(s)
    n = len(listed) or a.check or a.n
    counts = {k: len(v) for k, v in by_task.items()} if listed else split_counts(n, sorted(programs))
    if a.keep_tasks:
        counts = {k: v for k, v in counts.items() if k in a.keep_tasks}
    rec_parts = []
    out = Path(a.out).resolve() if a.out else Path.cwd() / f"libero_check_{os.getpid()}.hdf5"
    parts = Path(str(out) + ".tasks")
    parts.mkdir(parents=True, exist_ok=True)
    att = ok = pn = pok = pmiss = 0
    pmiss_tasks = []
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(REPO), os.environ.get("PYTHONPATH", "")]).rstrip(os.pathsep))
    for k, nk in counts.items():
        if not nk:
            continue
        cmd = [sys.executable, "-m", "benchmarks.libero.collect", f"{SUITE}/{k}", str(programs[k])]
        cmd += ["--check", str(nk)] if a.check else [str(nk), str(parts / f"demo_t{k}.hdf5")]
        cmd += ["--seed-start", str(a.seed_start + k * TASK_SEED_STRIDE), "--workers", str(a.workers),
                "--action-noise", str(a.action_noise), "--perturb-share", str(a.perturb_share)]
        cmd += [f"--perturb={x}" for x in a.perturb]
        if listed:
            cmd += ["--seeds", ",".join(map(str, by_task[k]))]
        if a.check and a.record:
            rec_parts.append(parts / f"rec_t{k}.hdf5")
            cmd += ["--record", str(a.record), "--record-out", str(rec_parts[-1])]
        print(f"task {k}: {nk} from {programs[k].name}", flush=True)
        r = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=str(REPO))
        text = r.stdout + r.stderr
        tail = [l for l in text.splitlines() if "succeeded" in l or "attempts" in l or "failed seed" in l]
        print("\n".join(f"  {l}" for l in tail[-12:]), flush=True)
        if r.returncode:
            raise SystemExit(f"task {k} failed:\n{text[-3000:]}")
        m = re.findall(r"(\d+)/(\d+) succeeded", text) if a.check else re.findall(r"attempts (\d+) kept (\d+)", text)
        if m:
            x, y = map(int, m[-1])
            att += y if a.check else x
            ok += x if a.check else y
        m = re.findall(r"perturbed episodes completed (\d+)/(\d+)", text)
        if m:
            pok += int(m[-1][0])
            pn += int(m[-1][1])
        m = re.findall(r"(\d+) episodes chosen for a perturbation never reached", text)
        if m:
            pmiss += int(m[-1])
            pmiss_tasks.append(k)
    miss = (f"; {pmiss} episodes (tasks {', '.join(f't{t}' for t in pmiss_tasks)}) chosen for a perturbation never "
            "reached its step, so they were not perturbed" if pmiss else "")
    if a.check:
        if a.record:
            from benchmarks.robosuite_common.scripted_collect import merge_records
            order = listed or [a.seed_start + k * TASK_SEED_STRIDE + j for k in sorted(counts) for j in range(counts[k])]
            have = [p_ for p_ in rec_parts if p_.exists()]
            nrec = merge_records(have, a.record_out or str(out), order, a.record)
            print(f"recorded {nrec} episodes (failed, up to 50, and the first {a.record}) -> {a.record_out or out}")
        shutil.rmtree(parts, ignore_errors=True)
        print(f"check {SUITE}: {ok}/{att} succeeded; perturbed episodes completed {pok}/{pn}{miss}")
        return
    total = i = 0
    with h5py.File(out, "w") as fo:
        g = fo.create_group("data")
        for k in sorted(counts):
            src = parts / f"demo_t{k}.hdf5"
            if not src.exists():
                continue
            with h5py.File(src, "r") as fi:
                lang = json.loads(fi["data"].attrs["problem_info"])["language_instruction"]
                for key in sorted(fi["data"], key=lambda s: int(s.split("_")[-1])):
                    fi.copy(fi["data"][key], g, f"demo_{i}")
                    g[f"demo_{i}"].attrs["task_id"] = k
                    g[f"demo_{i}"].attrs["language"] = lang
                    total += int(fi["data"][key].attrs["num_samples"])
                    i += 1
            src.unlink()
        g.attrs["env_args"] = json.dumps({"env_name": SUITE, "benchmark": "libero", "program": td.name,
                                          "tasks": {str(k): v for k, v in counts.items()},
                                          "action_noise": a.action_noise, "perturb": a.perturb,
                                          "perturb_share": a.perturb_share})
        g.attrs["num_samples"] = total
        g.attrs["total"] = total
        g.attrs["seed"] = a.seed_start
        g.attrs["macros_image_convention"] = "opengl"
    eps = []   # per-task episode sidecars (graph_collect writes <part>.episodes.json), merged and tagged with the task
    for k in sorted(counts):
        sc = parts / f"demo_t{k}.hdf5.episodes.json"
        if sc.exists():
            eps += [dict(e, task_id=k) for e in json.loads(sc.read_text())]
            sc.unlink()
    if eps:
        Path(str(out) + ".episodes.json").write_text(json.dumps(eps, indent=0))
    shutil.rmtree(parts, ignore_errors=True)
    print(f"attempts {att} kept {ok} ({total} samples); perturbed episodes completed {pok}/{pn}{miss}")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("task", help="libero_10 or libero_10/K")
    p.add_argument("program_dir")
    p.add_argument("n", type=int, nargs="?")
    p.add_argument("out", nargs="?")
    p.add_argument("--check", type=int, default=0)
    p.add_argument("--seed-start", type=int, required=True)
    p.add_argument("--action-noise", type=float, default=0.0)
    p.add_argument("--perturb", action="append", default=[])
    p.add_argument("--perturb-share", type=float, default=1.0)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seeds", default="", help="check exactly these scene seeds")
    p.add_argument("--record", type=int, default=0, help="check: record failed episodes and the first K")
    p.add_argument("--record-out", default="", help="where --record writes (data/ep_<seed>)")
    p.add_argument("--tasks", default="", help="libero_10: only these tasks K,.. (N split over them)")
    p.add_argument("--keep-tasks", default="", help="libero_10: N split over every present task, only these collected")
    a = p.parse_args(argv)
    sys.path.insert(0, str(REPO))
    listed = [int(x) for x in a.seeds.split(",") if x.strip()] if a.check else []
    n = len(listed) or a.check or a.n
    if not n or (not a.check and not a.out):
        p.error("N and OUT.hdf5 are required unless --check N is given")
    from benchmarks.robosuite_common.perturb import Spec
    for s in a.perturb:
        Spec.parse(s)
    if "/" not in a.task and multi_programs(Path(a.program_dir)):
        return collect_multi(a)   # each per-task child checks its own seeds
    for lo, hi, what in RESERVED:   # one scene per attempt: seeds S .. S + N - 1, or the listed ones
        if (any(lo <= s < hi for s in listed) if listed else (a.seed_start < hi and a.seed_start + n > lo)):
            p.error(f"seeds {lo:,}-{hi - 1:,} are {what}: choose other seeds")
    td = Path(a.program_dir).resolve()
    if not (td / "workflow" / "workflow.json").exists():
        p.error(f"{td}: no workflow/workflow.json (GaP privileged code) and no t0..t9 subfolders")
    from benchmarks.libero.env import make_env
    from benchmarks.robosuite_common import graph_collect
    if (td / "task.json").exists():   # a frozen program records the task it was authored for
        env_name = json.loads((td / "task.json").read_text())["environment"]["env_name"]
        if env_name != a.task:
            p.error(f"{td} is privileged code of {env_name}, not {a.task}")
    out = Path(a.out).resolve() if a.out else Path.cwd() / f"libero_check_{os.getpid()}.hdf5"
    env = make_env(a.task, obs="lowdim")
    lang = env.language
    env.close()
    env_args = {"env_name": a.task, "benchmark": "libero", "program": td.name, "teacher_kind": "gap_graph"}
    graph_collect.collect("benchmarks.libero.env", env_args, a.task, td, n, out, a.seed_start, a.perturb,
                          a.perturb_share, a.action_noise, a.workers, "lowdim" if a.check else "image", bool(a.check),
                          seeds=listed or None, record=a.record,
                          record_out=(a.record_out or str(out)) if a.check and a.record else None,
                          extra_attrs={"problem_info": json.dumps({"language_instruction": lang}),
                                       "macros_image_convention": "opengl"})


if __name__ == "__main__":
    main()
