"""Measure the fixed facts about a robosuite-family task once, so every agent starts from them.

Model geometry, the action-to-motion law, the expanded success predicate, what the
reset distribution randomizes, and whether the evaluation repeats are all constant for
a task. `sim_adapters.briefing.render` formats the dict this returns.
"""

from __future__ import annotations

from typing import Any

from sim_adapters.backends.robosuite.common.statefacts import (
    determinism_check, merge_kinematics, reset_distribution, reset_env,
)

MAX_KINEMATIC_SAMPLES = 16


def measure(backend: Any, env: Any, *, reset_seeds: int = 64, determinism_seeds: int = 3,
            determinism_steps: int = 60) -> dict[str, Any]:
    task = backend.task
    start = int(task["evaluation"]["splits"]["development"]["seed_start"])
    briefing: dict[str, Any] = {
        "schema_version": "agent2policy-briefing/1",
        "task": task["id"],
        "environment": task["environment"]["env_name"],
    }
    backend.reset(env, start)
    briefing["control"] = backend.control_digest(env)
    briefing["success"] = backend.success_digest(env)
    briefing["graph_runtime"] = backend.graph_runtime_digest(env)
    # Sample geometry over several resets rather than once: some benchmarks resample
    # object dimensions every episode, and a single sample printed as a constant is an
    # invitation to hard-code a number that is only right once.
    shape_seeds = list(range(start, start + max(1, min(reset_seeds, MAX_KINEMATIC_SAMPLES))))
    samples = []
    for seed in shape_seeds:
        reset_env(backend, env, seed)
        samples.append(backend.kinematic_digest(env))
    briefing["kinematics"] = merge_kinematics(samples, shape_seeds)
    briefing["embodiment"] = backend.embodiment_digest(env)
    briefing["reset_distribution"] = reset_distribution(
        backend, env, range(start, start + reset_seeds), anchors=backend.anchor_frames(env))
    if determinism_seeds > 0:
        briefing["determinism"] = determinism_check(
            backend, env, range(start, start + determinism_seeds), steps=determinism_steps)
    return briefing
