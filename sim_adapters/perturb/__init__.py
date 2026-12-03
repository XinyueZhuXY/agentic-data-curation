"""Perception errors: realistic camera, depth, timing and robot-calibration error in a vision policy's view.

The simulator and the success check stay exact; only what the policy is told is
corrupted. Each episode's errors are drawn from its seed. A task-level setting is part
of the environment: its draws go to a private file beside the ledger, never to a report.

    base.py      the Perturbation interface and the Frame it acts on
    registry.py  @register, presets (TOML data in presets/)
    model.py     PerceptionModel: one episode's draws, applied frame by frame
    camera.py depth.py timing.py color.py robot.py   the perturbation types

Add a type: one class with @register("name") in one of those modules (or a new module
imported below). Add a preset: one TOML file in presets/.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Mapping

from sim_adapters.perturb import camera, color, depth, robot, timing  # noqa: F401  -- registers the types
from sim_adapters.perturb.base import Cameras, Frame, Perturbation  # noqa: F401
from sim_adapters.perturb.model import PerceptionModel  # noqa: F401
from sim_adapters.perturb.registry import available_presets, load_preset, register  # noqa: F401


def parse_profile(spec: Any, supported: set[str] | None = None) -> dict[str, Any]:
    """A preset name, a TOML path or a parsed preset -> {"preset": name, "entries": [...]}; {} for none.

    `supported` is what the backend can apply; a preset that needs more is refused.
    """
    if spec in (None, "", "none") or (isinstance(spec, Mapping) and not spec):
        return {}
    preset = load_preset(spec)
    if supported is not None:
        missing = preset.needs() - set(supported)
        if missing:
            raise ValueError(f"perception preset {preset.name!r} needs {', '.join(sorted(missing))}, "
                             "which this backend cannot apply")
    return preset.as_dict()


def draws_path(task: Mapping[str, Any]) -> Path:
    from sim_adapters import site

    ledger = (task.get("evaluation") or {}).get("budget_ledger")
    base = Path(ledger).parent if ledger else site.runs_root() / str(task.get("id"))
    return base / "perception_draws.jsonl"


def record_hidden_draws(task: Mapping[str, Any], seed: int, draws: Mapping[str, Any]) -> None:
    path = draws_path(task)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(json.dumps({"seed": seed, "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                 "draws": draws}, default=str) + "\n")
