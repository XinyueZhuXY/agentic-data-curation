"""Running episodes: the in-process worker pool and the shared out-of-process runner.

Both produce the same trial records, one per seed, and append each finished trial to a
crash-safe partial file so an interrupted final split can resume.
"""

from __future__ import annotations

import dataclasses
import json
import math
import multiprocessing as mp
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np


# --- records -----------------------------------------------------------------


def json_safe(value: Any) -> Any:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return json_safe(dataclasses.asdict(value))
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Mapping):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return [json_safe(item) for item in sorted(value, key=str)]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    return value


def record_partial(partial: Path, run_key: str, trial: Mapping[str, Any]) -> None:
    """Append one finished trial; one writer per file, so a complete line is recoverable."""
    partial.parent.mkdir(parents=True, exist_ok=True)
    with partial.open("a") as handle:
        handle.write(json.dumps({"run_key": run_key, "trial": trial}) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def load_partial_trials(directory: Path, run_key: str) -> dict[int, dict[str, Any]]:
    """Recover complete episode lines; ignore torn or unrelated records."""
    recovered: dict[int, dict[str, Any]] = {}
    if not directory.is_dir():
        return recovered
    for path in sorted(directory.glob("worker_*.jsonl")):
        try:
            lines = path.read_text().splitlines()
        except OSError:
            continue
        for line in lines:
            try:
                record = json.loads(line)
                trial = record["trial"]
                if record.get("run_key") == run_key:
                    recovered[int(trial["seed"])] = trial
            except (KeyError, TypeError, ValueError, json.JSONDecodeError):
                continue
    return recovered


def crashed_trial(seed: int, reason: str, kind: str) -> dict[str, Any]:
    """The record of an episode whose runtime died before it reported."""
    row: dict[str, Any] = {
        "seed": seed, "success": False, "steps": 0, "reward": 0.0,
        "termination_reason": reason, "close_kind": None, "initial": None, "final": None,
        "joint_margin": {}, "pinned_joints": [], "trace": None, "video": None,
    }
    if kind == "graph":
        row["graph"] = {"exit_status": "crashed", "execution_success": False, "duration_seconds": None,
                        "trace_path": None, "trace_summary": None, "checkpoints": [], "error": reason}
    return row


def remove_tree(path: Path) -> None:
    """GaP copies workflow scripts into traces read-only; make them writable first."""
    if not path.exists():
        return
    for item in [path, *path.rglob("*")]:
        try:
            item.chmod(item.stat().st_mode | 0o700)
        except OSError:
            pass
    shutil.rmtree(path, ignore_errors=True)


def chunks(values: list[int], count: int) -> list[list[int]]:
    return [values[index::count] for index in range(count) if values[index::count]]


# --- in process --------------------------------------------------------------


def _worker(payload: tuple[list[int], dict[str, Any]]) -> list[dict[str, Any]]:
    seeds, config = payload
    from sim_adapters import profiles
    from sim_adapters.backends.base import load_backend
    from sim_adapters.code_policy import load_code_policy
    from sim_adapters.spec import load_task_spec

    task = load_task_spec(Path(config["task"]))
    if config.get("profile"):
        profiles.configure_task_profile(task, config["profile"], config.get("skill_registries"))
    backend = load_backend(task)
    kind = config["kind"]
    artifact: Any = (load_code_policy(Path(config["artifact"]), backend.code_form) if kind == "code"
                     else Path(config["artifact"]))
    width, height = profiles.camera_size(task, config["width"], config["height"])
    vision = profiles.uses_cameras(task)   # vision and hybrid render the cameras
    env = backend.make_env(
        render=bool(config["video_dir"]) or vision,
        camera=profiles.cameras(task, config["camera"])[0], width=width, height=height,
        render_gpu=config["render_gpu"],
    )
    partial = Path(config["partial_dir"]) / f"worker_{os.getpid()}.jsonl"
    results: list[dict[str, Any]] = []
    try:
        for seed in seeds:
            trial = backend.run_one(env, kind, artifact, seed, config)
            results.append(trial)
            record_partial(partial, config["run_key"], trial)
        return results
    finally:
        env.close()


def run_in_process(task: Mapping[str, Any], kind: str, artifact: Path, seeds: list[int],
                   config: Mapping[str, Any], record: Callable[[Mapping[str, Any]], None]
                   ) -> list[dict[str, Any]]:
    """Split the seeds over `config['workers']` spawned processes, one env each."""
    from sim_adapters import site

    del task, record  # workers rebuild the task from config["task"] and record their own partials
    groups = chunks(list(seeds), min(int(config["workers"]), len(seeds))) if seeds else []
    gpus = site.gpus()
    payloads = [(group, {**config, "kind": kind, "artifact": str(artifact),
                         "render_gpu": (config["render_gpu"] if config.get("render_gpu") is not None
                                        else gpus[index % len(gpus)])})
                for index, group in enumerate(groups)]
    if len(payloads) == 1:
        return _worker(payloads[0])
    if not payloads:
        return []
    with mp.get_context("spawn").Pool(len(payloads)) as pool:
        return [trial for group in pool.map(_worker, payloads) for trial in group]


# --- out of process ----------------------------------------------------------


@dataclasses.dataclass
class Job:
    """One child process of an out-of-process backend.

    The child appends one JSON row per finished episode to `results`; `seed_of(row)`
    names the harness seed a row belongs to (None for a row of another job).
    """

    seeds: list[int]
    command: list[str]
    cwd: Path
    results: Path
    log: Path
    seed_of: Callable[[Mapping[str, Any]], int | None]
    environ: Mapping[str, str] = dataclasses.field(default_factory=dict)  # added to the device's


def read_rows(path: Path) -> list[dict[str, Any]]:
    try:
        lines = path.read_text().splitlines()
    except OSError:
        return []
    rows = []
    for line in lines:
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue  # a row being written right now
    return rows


def run_jobs(make_jobs: Callable[[list[int], int], list[Job]], seeds: list[int], *,
             devices: list[int], environ: Callable[[int], dict[str, str]],
             to_trial: Callable[[int, Mapping[str, Any], Job], dict[str, Any]],
             record: Callable[[Mapping[str, Any]], None], kind: str, retries: int = 1,
             poll_seconds: float = 5.0) -> list[dict[str, Any]]:
    """Run child jobs, one per free device, and return one trial per seed.

    `make_jobs(seeds, attempt)` splits seeds into jobs. Rows are converted with
    `to_trial` and recorded as they arrive, so a parent killed mid-sweep still leaves
    every finished episode on disk. Seeds a finished job never reported are handed to
    `make_jobs` again, `retries` times; after that they become crash rows.
    """
    trials: dict[int, dict[str, Any]] = {}
    logs: list[Path] = []
    remaining = list(seeds)
    for attempt in range(retries + 1):
        queue = make_jobs(remaining, attempt) if remaining else []
        free = list(devices)
        running: list[tuple[Job, subprocess.Popen, Any, int]] = []
        while queue or running:
            while queue and free:
                job, device = queue.pop(0), free.pop(0)
                job.results.parent.mkdir(parents=True, exist_ok=True)
                job.log.parent.mkdir(parents=True, exist_ok=True)
                handle = job.log.open("w")
                logs.append(job.log)
                process = subprocess.Popen(job.command, cwd=job.cwd, env={**environ(device), **job.environ},
                                           stdout=handle, stderr=subprocess.STDOUT)
                running.append((job, process, handle, device))
            time.sleep(poll_seconds)
            for entry in list(running):
                job, process, handle, device = entry
                finished = process.poll() is not None
                for row in read_rows(job.results):
                    seed = job.seed_of(row)
                    if seed is None or seed not in job.seeds or seed in trials:
                        continue
                    trials[seed] = to_trial(seed, row, job)
                    record(trials[seed])
                if finished:
                    handle.close()
                    running.remove(entry)
                    free.append(device)
        remaining = [seed for seed in seeds if seed not in trials]
    for seed in remaining:
        reason = ("runner_crash: the runtime wrote no row for this seed "
                  f"{retries + 1} times; see the logs beside {logs[-1] if logs else 'the traces'}")
        trials[seed] = crashed_trial(seed, reason, kind)
        record(trials[seed])
    return [trials[seed] for seed in seeds]


def runtime_trial(seed: int, row: Mapping[str, Any], *, kind: str, trace: Path | None, evidence: Path,
                  config: Mapping[str, Any], violations: list[str], final_extra: Mapping[str, Any],
                  runner_row: Path, video: Path | None = None) -> dict[str, Any]:
    """The trial record for one row of an out-of-process runtime (VABAR, YAM twin, ...).

    Rows carry `success`, `episode_length`, `reward`, `close_kind`, `termination_reason`,
    `wall_s`, and for graphs `graph_error`. `evidence` is the folder the runtime's step
    recorder wrote `steps.jsonl` and `logs.jsonl` into; they move into the GaP trace, so
    the trial carries the same joint margins, step trace and node evidence as an
    in-process one. A tool the profile forbids, found in the episode's trace, voids the
    success.
    """
    from sim_adapters.evidence import LOGS_FILE, STEPS_FILE, episode_evidence, limit_violations, read_rows
    from sim_adapters.graph_report import graph_trace_summary, settle_trace

    steps = read_rows(evidence / STEPS_FILE)
    # evaluation.joint_limit_margin (optional): an episode that brings an arm joint within min_rad of a stop fails
    rule = (json.loads(Path(config["task"]).read_text()).get("evaluation") or {}).get("joint_limit_margin")
    near_stop = limit_violations(steps, rule) if rule else []
    has_trace = kind == "graph" and trace is not None and trace.is_dir()
    if has_trace:
        for name in (STEPS_FILE, LOGS_FILE):
            if (evidence / name).is_file():
                shutil.copyfile(evidence / name, trace / name)
    summary = graph_trace_summary(str(trace)) if has_trace else None
    success = bool(row.get("success")) and not violations and not near_stop
    error = row.get("graph_error") or row.get("policy_error")
    if violations:
        reason = f"surface_violation: {', '.join(violations)}"
    elif near_stop:
        reason = "joint_limit: " + ", ".join(
            f"{hit['joint']} {math.degrees(hit['min_rad']):.1f} deg from its stop (step {hit['first_t']})"
            for hit in near_stop) + (" (the object did hang)" if row.get("success") else "")
    elif success:
        reason = "native_success"
    elif error:
        reason = str(error)
    elif kind == "code" and row.get("terminal_reason"):
        reason = str(row["terminal_reason"])
    else:
        reason = f"{kind}_{row.get('close_kind') or 'failure'}: {row.get('termination_reason', '')}"
    measured = episode_evidence(steps, int(config.get("trace_steps") or 0))
    trial: dict[str, Any] = {
        "seed": seed, "success": success, "steps": int(row.get("episode_length") or 0),
        "reward": float(row.get("reward") or 0.0), "termination_reason": reason,
        "close_kind": row.get("close_kind"),
        "events": (summary or {}).get("logs", []) if kind == "graph" else list(row.get("events") or []),
        "initial": measured["initial"], "final": {**(measured["final"] or {}), **final_extra},
        "joint_margin": measured["joint_margin"], "pinned_joints": measured["pinned_joints"],
        "joint_limit_violations": near_stop,
        "trace": None if success else measured["trace"],
        "video": str(video) if video is not None and video.is_file() else None,
    }
    if kind == "graph":
        kept, context = settle_trace(str(trace) if has_trace else None, success, config.get("trace_level", "summary"))
        trial["graph"] = {
            "exit_status": ("success" if row.get("termination_reason") == "graph finished" and not error
                            else "failure"),
            "execution_success": not error, "duration_seconds": row.get("wall_s"),
            "trace_path": kept, "trace_summary": summary, "checkpoints": None,
            "error": str(error) if error else None,
            "surface_violations": violations, "runner_row": str(runner_row),
        }
        if context is not None:
            trial["graph_failure_context"] = context
    return trial


def audit_trace(trace: Path | None, allowed: Callable[[str], bool] | None) -> list[str]:
    """Tools an episode actually called that its profile forbids, read from its GaP trace."""
    if allowed is None or trace is None:
        return []
    try:
        payload = json.loads((trace / "dag_trace.json").read_text())
    except (OSError, ValueError):
        return []
    called = {str((event.get("detail") or {}).get("tool") or "") for event in payload.get("events", [])
              if event.get("event_type") == "subcall_recorded"}
    return sorted(name for name in called if name and not allowed(name))
