#!/usr/bin/env python3
"""The failure analysis on a multi-task benchmark (LIBERO-10): one analysis per task, one FAILURE_ANALYSIS.md.

    failure_analysis_by_task.py --root ROOT --name NAME --data D --eval E [--eval E2 ...] --run .../failure_analysis/run [--workers 16]

The privileged code differs per task (one graph per task), so demos and recorded runs are split by task: demos by
their `task_id` attribute (benchmarks/libero/collect.py, multi-task collect), recorded runs by theirs (eval.py
--record). For each task with demos and recorded runs, a view workspace ROOT/failure_analysis_ws/NAME/t<k>/ holds
results/data/D/demo.hdf5 and results/evals/E/rollouts/shard_00.hdf5 made of HDF5 external links to that task's
episodes (no copies), and the failure analysis runs there. ROOT/failure_analysis/NAME/FAILURE_ANALYSIS.md = one section per task (the
task's own FAILURE_ANALYSIS.md, headings pushed down one level, or the reason it could not run); the per-task folders
are kept beside it.

RoboTwin robotwin10 (demo env_args env_name "robotwin10", benchmarks/robotwin/multitask.py merge; or --rt10): demos split
by `task_id` as above; recorded runs from evals/E/rollouts/<task>_shard<k>.hdf5 (the multi-task eval: data/demo_<uid> ->
the task's own recording data/demo_<scene seed>, uid = (task id + 1) * 1e8 + scene seed). Each task's view is what
the single-task RoboTwin failure analysis expects: demo.hdf5 whose env_args name the task (env_name = task, code_dir =
CODE_DIR/<task>), rollouts/shard_00.hdf5 with data/demo_<scene seed> (the seed that rebuilds the scene), an
eval.json with that task's episodes under their scene seeds, and its own copy of the failure analysis package (the --run
folder) whose task.json is the folder's tasks/<task>.json (the tool reads task.json beside `run`).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import h5py

RT10_TASKS = ["click_bell", "place_mouse_pad", "turn_switch", "stamp_seal", "move_can_pot", "move_pillbottle_pad",
              "pick_dual_bottles", "handover_block", "place_bread_basket", "blocks_ranking_size"]   # benchmarks/robotwin/multitask.py TASKS
RT10_UID = 100_000_000      # the multi-task eval's uid(): (task id + 1) * RT10_UID + scene seed


def demo_tasks(path: Path) -> dict[int, list[str]]:
    out: dict[int, list[str]] = {}
    with h5py.File(path, "r") as f:
        for k in sorted(f["data"], key=lambda s: int(s.split("_")[-1])):
            t = f["data"][k].attrs.get("task_id")
            if t is None:   # a single-task file: its env_args name the task
                name = json.loads(f["data"].attrs.get("env_args", "{}")).get("env_name", "")
                t = int(name.split("/")[1]) if "/" in name else -1
            out.setdefault(int(t), []).append(k)
    return out


def rollout_tasks(d: Path) -> dict[int, list[tuple[Path, str]]]:
    out: dict[int, list[tuple[Path, str]]] = {}
    for f in sorted(d.glob("shard_*.hdf5")):
        with h5py.File(f, "r") as h:
            for k in h:
                out.setdefault(int(h[k].attrs["task_id"]), []).append((f.resolve(), k))
    return out


def rt10_rollout_tasks(d: Path) -> dict[int, list[tuple[Path, str, str]]]:
    """robotwin10 recorded runs: task id -> [(recording file, group path in it, view key data/demo_<scene seed>)],
    from rollouts/<task>_shard<k>.hdf5. The links' own targets are used when they exist, else the same recording
    under ../<task>/eval_steps/shard<k>.hdf5 (an eval folder moved after writing)."""
    out: dict[int, list[tuple[Path, str, str]]] = {}
    for f in sorted(d.glob("*_shard*.hdf5")):
        task = f.name.rsplit("_shard", 1)[0]
        if task not in RT10_TASKS:
            print(f"skipping {f.name}: not a robotwin10 task", flush=True)
            continue
        tid = RT10_TASKS.index(task)
        fallback = d.parent / task / "eval_steps" / ("shard" + f.name.rsplit("_shard", 1)[1])
        seen = set()
        with h5py.File(f, "r") as h:
            g = h.get("data") or {}
            for k in sorted(g, key=lambda s: int(s.rsplit("_", 1)[1])):
                uid = int(k.rsplit("_", 1)[1])
                seed = uid - (tid + 1) * RT10_UID
                if not 0 <= seed < RT10_UID:
                    raise SystemExit(f"{f}:{k}: uid {uid} is not task {tid} ({task})")
                lk = g.get(k, getlink=True)
                if isinstance(lk, h5py.ExternalLink):
                    src, path = Path(lk.filename), lk.path
                    if not src.is_absolute():
                        src = f.parent / src
                    if not src.exists():
                        src = fallback
                else:   # a real group in the rollouts file itself
                    src, path = f, f"data/{k}"
                path = "/" + path.lstrip("/")
                if seed in seen:
                    print(f"{f.name}: scene seed {seed} twice; keeping the first", flush=True)
                    continue
                seen.add(seed)
                out.setdefault(tid, []).append((src.resolve(), path, f"data/demo_{seed}"))
    return out


def libero_rollout_tasks(d: Path) -> dict[int, list[tuple[Path, str, str]]]:
    return {t: [(f, "/" + k, k) for f, k in eps] for t, eps in rollout_tasks(d).items()}


def rt10_tool(run: Path, ws: Path, task: str) -> Path:
    """A copy of the failure analysis package (the --run folder) for one task: task.json = tasks/<task>.json."""
    src = run.parent
    spec = src / "tasks" / f"{task}.json"
    if not spec.exists():
        raise FileNotFoundError(f"{spec} (no failure-analysis task description for {task})")
    dst = ws / "tool" / src.name
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "tasks"))
    shutil.copy(spec, dst / "task.json")
    return dst / run.name


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True); p.add_argument("--name", required=True); p.add_argument("--data", required=True)
    p.add_argument("--eval", action="append", required=True); p.add_argument("--run", required=True)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--rt10", action="store_true", help="RoboTwin robotwin10 (default: when the demos' env_args say so)")
    a = p.parse_args()
    root = Path(a.root).resolve()
    a.run = str(Path(a.run).resolve())
    W = root / "failure_analysis_ws" / a.name
    demo = (root / "data" / a.data / "demo.hdf5").resolve()
    if not demo.exists():   # the raw demos (with images) were released; the low-dim copy has the same states
        demo = (root / "data" / a.data / "demo_lowdim.hdf5").resolve()
    with h5py.File(demo, "r") as f:
        top_attrs = dict(f["data"].attrs)
    env_args = json.loads(top_attrs.get("env_args", "{}") or "{}")
    rt10 = a.rt10 or env_args.get("env_name") == "robotwin10"
    dt = demo_tasks(demo)
    rt = {e: (rt10_rollout_tasks if rt10 else libero_rollout_tasks)(root / "evals" / e / "rollouts") for e in a.eval}
    env = dict(os.environ)
    if rt10:   # the per-task package copies live outside the code tree: point their scene at the RoboTwin adapter
        env.setdefault("ROBOTWIN_ADAPTER", str(Path(a.run).resolve().parents[2] / "benchmarks" / "robotwin"))
    tname = (lambda k: RT10_TASKS[k] if 0 <= k < len(RT10_TASKS) else "?") if rt10 else (lambda k: "")
    sections = []
    tasks = sorted(set(dt) & set().union(*[set(r) for r in rt.values()]))
    skipped = sorted(set().union(*[set(r) for r in rt.values()]) - set(dt))
    for k in tasks:
        ws = W / f"t{k}"
        dd = ws / "results" / "data" / a.data
        dd.mkdir(parents=True, exist_ok=True)
        with h5py.File(dd / "demo.hdf5", "w") as f:
            g = f.create_group("data")
            for at, v in top_attrs.items():
                g.attrs[at] = v
            if rt10:   # failure_analysis_scene.py rebuilds scenes of env_args' env_name with code_dir's <task>.py if any
                ea = json.loads(json.dumps(env_args))
                ea["env_name"] = tname(k)
                kw = ea.setdefault("env_kwargs", {})
                if kw.get("teacher_dir"):
                    kw["teacher_dir"] = os.path.join(kw["teacher_dir"], tname(k))
                g.attrs["env_args"] = json.dumps(ea)
            for key in dt[k]:   # the source's own keys: the failure analysis resolves links and looks keys up by name
                g[key] = h5py.ExternalLink(str(demo), f"/data/{key}")
        evs = []
        for e in a.eval:
            eps = rt[e].get(k, [])
            if not eps:
                continue
            ed = ws / "results" / "evals" / e / "rollouts"
            ed.mkdir(parents=True, exist_ok=True)
            with h5py.File(ed / "shard_00.hdf5", "w") as f:
                for src, path, key in eps:
                    f[key] = h5py.ExternalLink(str(src), path)
            ej = root / "evals" / e / "eval.json"
            if ej.exists():
                r = json.loads(ej.read_text())
                r["per_episode"] = [x for x in r.get("per_episode", []) if int(x.get("task_id", -1)) == k]
                if rt10:   # the task's own seeds, as the single-task eval.json and the view's rollouts name them
                    r["per_episode"] = [dict(x, uid=x["seed"], seed=int(x.get("scene_seed", int(x["seed"]) % RT10_UID)))
                                        for x in r["per_episode"]]
                    r["seeds"] = [x["seed"] for x in r["per_episode"]]
                    r["task"] = tname(k); r.pop("per_task", None)
                r["n"] = len(r["per_episode"]); r["successes"] = sum(bool(x["success"]) for x in r["per_episode"])
                (ws / "results" / "evals" / e / "eval.json").write_text(json.dumps(r, indent=1))
            evs.append(e)
        try:
            run_k = str(rt10_tool(Path(a.run), ws, tname(k))) if rt10 else a.run
        except FileNotFoundError as ex:
            run_k = None
            r = subprocess.CompletedProcess([], 1, "", f"no failure-analysis task description: {ex}")
        if run_k:
            cmd = [sys.executable, run_k, f"{a.name}_t{k}", "--data", a.data] + [x for e in evs for x in ("--eval", e)] + ["--workers", str(a.workers)]
            r = subprocess.run(cmd, cwd=ws, capture_output=True, text=True, env=env)
            (ws / "run.log").write_text(r.stdout + r.stderr)
        md = ws / "results" / "failure_analysis" / f"{a.name}_t{k}" / "FAILURE_ANALYSIS.md"
        n_runs = sum(len(rt[e].get(k, [])) for e in a.eval)
        head = f"## Task {k}" + (f" ({tname(k)})" if rt10 else "") + f"\n\n{len(dt[k])} demos, {n_runs} recorded runs.\n\n"
        if r.returncode == 0 and md.exists():
            body = "\n".join(("#" + l) if l.startswith("#") else l for l in md.read_text().splitlines())
        else:
            body = "The analysis did not run for this task: " + ((r.stdout + r.stderr).strip().splitlines() or ["?"])[-1]
        sections.append(head + body + "\n")
        print(f"task {k}: {'ok' if r.returncode == 0 else 'failed'}", flush=True)
    out = root / "failure_analysis" / a.name
    out.mkdir(parents=True, exist_ok=True)
    SUITE_NAME = "RoboTwin 2.0 robotwin10" if rt10 else {"libero_goal": "LIBERO-Goal"}.get(os.environ.get("LIBERO_SUITE", ""), "LIBERO-10")
    intro = (f"# Failure analysis: {a.name}\n\nOne analysis per {SUITE_NAME} task (each task has its own privileged code), from "
             f"data `{a.data}` and recorded runs of {', '.join(f'`{e}`' for e in a.eval)}. Tasks analysed: "
             f"{', '.join(f'{k} ({tname(k)})' if rt10 else str(k) for k in tasks) or 'none'}"
             + (f"; recorded runs of tasks without demos in `{a.data}`: {', '.join(map(str, skipped))}" if skipped else "")
             + ". Per-task material: `t<k>/` beside this file.\n\n")
    (out / "FAILURE_ANALYSIS.md").write_text(intro + "\n".join(sections))
    for k in tasks:
        src = W / f"t{k}" / "results" / "failure_analysis" / f"{a.name}_t{k}"
        if src.exists():
            shutil.copytree(src, out / f"t{k}", dirs_exist_ok=True)
    print(f"wrote {out / 'FAILURE_ANALYSIS.md'}")


if __name__ == "__main__":
    main()
