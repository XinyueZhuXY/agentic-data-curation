"""Perturbation types by name, and presets (pure data) that combine them.

A preset is a TOML file in `sim_adapters/perturb/presets/`:

    description = "..."
    [[perturbation]]
    type = "extrinsic"        # a registered name
    cameras = "fixed"         # parameters go straight to the type's constructor
    trans_m = 0.005
    rot_deg = 1.2

Adding a perturbation type: subclass `Perturbation`, decorate it with `@register("name")`,
and import its module in `sim_adapters/perturb/__init__.py`. Adding a preset: drop a TOML file.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

from sim_adapters.perturb.base import Perturbation

PRESETS_DIR = Path(__file__).resolve().parent / "presets"
TYPES: dict[str, type[Perturbation]] = {}


def register(name: str):
    def decorate(cls: type[Perturbation]) -> type[Perturbation]:
        if name in TYPES:
            raise ValueError(f"perturbation {name!r} registered twice")
        cls.name = name
        TYPES[name] = cls
        return cls
    return decorate


@dataclass
class Preset:
    name: str
    description: str
    entries: list[dict[str, Any]]

    def build(self) -> list[Perturbation]:
        out = []
        for entry in self.entries:
            params = {key: value for key, value in entry.items() if key != "type"}
            if entry["type"] not in TYPES:
                raise ValueError(f"unknown perturbation type {entry['type']!r}; known: {', '.join(sorted(TYPES))}")
            out.append(TYPES[entry["type"]](**params))
        return out

    def needs(self) -> set[str]:
        return {need for perturbation in self.build() for need in perturbation.needs}

    def as_dict(self) -> dict[str, Any]:
        return {"preset": self.name, "entries": self.entries}


def available_presets() -> list[str]:
    return sorted(path.stem for path in PRESETS_DIR.glob("*.toml"))


def load_preset(spec: Any) -> Preset:
    """A preset name, a path to a TOML file, or an already-parsed {"preset", "entries"} mapping."""
    if isinstance(spec, Mapping):
        if "entries" in spec:
            return Preset(str(spec.get("preset", "inline")), str(spec.get("description", "")),
                          [dict(entry) for entry in spec["entries"]])
        spec = spec.get("preset")
    path = Path(str(spec))
    if not path.suffix:
        path = PRESETS_DIR / f"{spec}.toml"
    if not path.is_file():
        raise ValueError(f"unknown perception preset {spec!r}; known: {', '.join(available_presets())}")
    data = tomllib.loads(path.read_text())
    return Preset(path.stem, str(data.get("description", "")), list(data.get("perturbation", [])))
