"""Task files: loading, validation and acceptance scoring.

A task is an instruction, a goal, an environment and an evaluation. Success is the
environment's native predicate; there are no stages. An optional `evaluation.speed`
adds a time limit (a slower success counts as a failure) and/or a throughput objective.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping

SCHEMA_VERSION = "agent2policy-task/2"
#: Keys a stage-based task file carried; they are rejected rather than silently ignored.
STAGE_KEYS = ("stages", "definitions", "semantic_entities", "demonstrations", "references",
              "physical_signals")
SPEED_KEYS = ("time_limit_s", "optimize_throughput")


class TaskSpecError(ValueError):
    """Raised when a task file cannot drive a reproducible run."""


def _require(mapping: Mapping[str, Any], key: str, kind: type, where: str) -> Any:
    value = mapping.get(key)
    if not isinstance(value, kind):
        raise TaskSpecError(f"{where}.{key} must be {kind.__name__}")
    return value


def validate_task_spec(spec: Mapping[str, Any]) -> None:
    if spec.get("schema_version") != SCHEMA_VERSION:
        raise TaskSpecError(f"schema_version must be {SCHEMA_VERSION}")
    stale = [key for key in STAGE_KEYS if key in spec]
    if stale:
        raise TaskSpecError(f"stage-based keys are not supported: {', '.join(stale)}")
    for key in ("id", "language_description", "goal"):
        _require(spec, key, str, "task")
    environment = _require(spec, "environment", dict, "task")
    _require(environment, "adapter", str, "task.environment")
    _require(environment, "env_name", str, "task.environment")
    evaluation = _require(spec, "evaluation", dict, "task")
    threshold = evaluation.get("acceptance_success_rate")
    if not isinstance(threshold, (int, float)) or not 0 <= threshold <= 1:
        raise TaskSpecError("task.evaluation.acceptance_success_rate must be in [0, 1]")
    if evaluation.get("comparator") not in {">", ">="}:
        raise TaskSpecError("task.evaluation.comparator must be > or >=")
    splits = _require(evaluation, "splits", dict, "task.evaluation")
    for name in ("development", "final"):
        split = _require(splits, name, dict, "task.evaluation.splits")
        for field in ("seed_start", "num_trials", "horizon"):
            value = split.get(field)
            if not isinstance(value, int) or value < (0 if field == "seed_start" else 1):
                raise TaskSpecError(f"task.evaluation.splits.{name}.{field} is invalid")
    development, final = splits["development"], splits["final"]
    if not (development["seed_start"] + development["num_trials"] <= final["seed_start"]
            or final["seed_start"] + final["num_trials"] <= development["seed_start"]):
        raise TaskSpecError("development and final seed ranges overlap")
    _validate_speed(spec)


def _validate_speed(spec: Mapping[str, Any]) -> None:
    speed = spec["evaluation"].get("speed")
    if speed is None:
        return
    if not isinstance(speed, dict) or set(speed) - set(SPEED_KEYS):
        raise TaskSpecError(f"task.evaluation.speed takes only {', '.join(SPEED_KEYS)}")
    limit, optimize = speed.get("time_limit_s"), speed.get("optimize_throughput", False)
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, (int, float)) or limit <= 0):
        raise TaskSpecError("task.evaluation.speed.time_limit_s must be a positive number of seconds")
    if not isinstance(optimize, bool):
        raise TaskSpecError("task.evaluation.speed.optimize_throughput must be true or false")
    if limit is None and not optimize:
        raise TaskSpecError("task.evaluation.speed sets neither a time limit nor a throughput objective")
    hz = spec["environment"].get("control_freq")
    if isinstance(hz, bool) or not isinstance(hz, (int, float)) or hz <= 0:
        raise TaskSpecError("task.evaluation.speed needs task.environment.control_freq (control steps per second)")
    if limit is not None:
        for name, split in spec["evaluation"]["splits"].items():
            if split["horizon"] < limit * hz:
                raise TaskSpecError(f"task.evaluation.splits.{name}.horizon ({split['horizon']} steps) ends "
                                    f"episodes before time_limit_s ({limit:g} s = {limit * hz:.0f} steps)")


TASKS = Path(__file__).resolve().parent / "tasks"


def task_path(path: str | Path) -> Path:
    """A task file: environment variables and ~ expanded; a relative path that does not exist from the current
    directory is looked up in sim_adapters/tasks/ (e.g. "mimicgen/mg1_coffee_d1.json")."""
    import os
    p = Path(os.path.expandvars(str(path))).expanduser()
    if not p.is_absolute() and not p.exists() and (TASKS / p).exists():
        return TASKS / p
    return p


def load_task_spec(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(task_path(path).read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise TaskSpecError(f"cannot read task spec {path}: {error}") from error
    if not isinstance(payload, dict):
        raise TaskSpecError("task spec root must be an object")
    validate_task_spec(payload)
    return payload


def pool_text(task: Mapping[str, Any], split: str) -> str:
    declared = task["evaluation"]["splits"][split]
    start = int(declared["seed_start"])
    return f"{start}-{start + int(declared['num_trials']) - 1}"


#: The held-out (final split) acceptance rate when a task file sets none (`evaluation.final_acceptance_success_rate`).
FINAL_ACCEPTANCE_RATE = 0.97


def acceptance_threshold(spec: Mapping[str, Any], split: str | None = None) -> float:
    """The acceptance rate of a split: the development rate, or for the final split its own (default 0.97)."""
    evaluation = spec["evaluation"]
    if split == "final":
        return float(evaluation.get("final_acceptance_success_rate", FINAL_ACCEPTANCE_RATE))
    return float(evaluation["acceptance_success_rate"])


def passes_threshold(rate: float, spec: Mapping[str, Any], split: str | None = None) -> bool:
    evaluation = spec["evaluation"]
    threshold = acceptance_threshold(spec, split)
    return rate > threshold if evaluation["comparator"] == ">" else rate >= threshold


def wilson(successes: int, trials: int, z: float = 1.96) -> tuple[float, float]:
    if trials == 0:
        return 0.0, 1.0
    p = successes / trials
    denominator = 1 + z * z / trials
    center = (p + z * z / (2 * trials)) / denominator
    radius = z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / denominator
    return center - radius, center + radius


def acceptance_report(successes: int, trials: int, spec: Mapping[str, Any], split: str | None = None) -> dict[str, Any]:
    """Score a measured sample and say so when the sample is too small to conclude."""
    evaluation = spec["evaluation"]
    threshold = acceptance_threshold(spec, split)
    rate = successes / trials if trials else 0.0
    low, high = wilson(successes, trials)
    report = {
        "comparator": evaluation["comparator"],
        "threshold": threshold,
        "success_rate": rate,
        "wilson95": [low, high],
        "passed": passes_threshold(rate, spec, split),
        "optimization_target": evaluation.get("optimization_target", 1.0),
    }
    if report["passed"] and low <= threshold:
        report["note"] = (
            f"{successes}/{trials} clears the threshold as a point estimate, but the 95% "
            f"interval reaches down to {low:.3f}. This sample does not demonstrate "
            f"{threshold:.2f} reliability; keep optimizing."
        )
    return report


def speed_spec(task: Mapping[str, Any]) -> dict[str, Any] | None:
    """The task's speed settings with its control rate, or None when the task sets none."""
    speed = task["evaluation"].get("speed")
    if not speed:
        return None
    return {"time_limit_s": speed.get("time_limit_s"),
            "optimize_throughput": bool(speed.get("optimize_throughput", False)),
            "control_freq_hz": float(task["environment"]["control_freq"])}


def speed_text(task: Mapping[str, Any]) -> str:
    """The goal's speed requirement in words; empty when the task sets none."""
    speed = speed_spec(task)
    if speed is None:
        return ""
    hz, limit = speed["control_freq_hz"], speed["time_limit_s"]
    parts = []
    if limit is not None:
        parts.append(f"An episode succeeds only if it ends within {limit:g} s of simulated time "
                     f"({limit * hz:.0f} control steps at {hz:g} Hz), counted from reset to the end of the "
                     "episode, including any settling the evaluator runs before scoring. A slower episode "
                     "counts as a failure (`over_time_limit`) even when the native success predicate holds.")
    if speed["optimize_throughput"]:
        parts.append("Faster is better: among policies that meet the acceptance rule, the one with the higher "
                     "throughput (successful episodes per hour of simulated time) is better, so once yours is "
                     "reliable, spend development episodes making it quicker before you freeze it.")
    parts.append("Every report's `speed` block gives the seconds per episode and the throughput; include the "
                 "median and p90 success time and the throughput in your final report.")
    return " ".join(parts)


def episode_seconds(trial: Mapping[str, Any], speed: Mapping[str, Any]) -> float:
    return int(trial.get("steps") or 0) / speed["control_freq_hz"]


def apply_time_limit(trials: list[dict[str, Any]], task: Mapping[str, Any]) -> None:
    """Turn every success that ran past the task's time limit into an `over_time_limit` failure."""
    speed = speed_spec(task)
    if speed is None or speed["time_limit_s"] is None:
        return
    limit = speed["time_limit_s"]
    for trial in trials:
        seconds = episode_seconds(trial, speed)
        if trial["success"] and seconds > limit:
            trial.update(success=False, over_time_limit=True, close_kind="over_time_limit",
                         termination_reason=f"over_time_limit ({seconds:.1f} s > {limit:g} s)")


def speed_report(trials: list[dict[str, Any]], task: Mapping[str, Any]) -> dict[str, Any] | None:
    """Episode times and throughput of a measured sample (after `apply_time_limit`)."""
    speed = speed_spec(task)
    if speed is None:
        return None
    seconds = [episode_seconds(trial, speed) for trial in trials]
    won = sorted(s for s, trial in zip(seconds, trials) if trial["success"])
    pick = lambda q: round(won[min(len(won) - 1, int(q * (len(won) - 1)))], 2)  # noqa: E731
    total = sum(seconds)
    return {**speed,
            "over_time_limit": sum(bool(trial.get("over_time_limit")) for trial in trials),
            "success_seconds_p50_p90_max": [pick(0.5), pick(0.9), round(won[-1], 2)] if won else None,
            "mean_episode_seconds": round(total / len(trials), 2) if trials else None,
            "throughput_per_hour": round(len(won) * 3600 / total, 1) if total else None}
