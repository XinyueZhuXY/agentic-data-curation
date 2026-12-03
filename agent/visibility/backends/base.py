"""The interface every simulator backend of the visibility report implements.

A backend rebuilds one recorded episode in its simulator (the way the benchmark's own tools replay recorded states),
writes recorded states into it and renders the policy cameras with segmentation:

    b = Backend(cfg)                  cfg: see Config below
    T = b.open(ep)                    ep: {"file", "group", "seed", "kind": "data" | "eval" | "check", "key"}
    names, parts, robot = b.objects() the measured objects: names, each one's simulator parts, robot flags
    out = b.render(t, rgb=False)      {camera: {"labels": (H, W) int16 object index or -1,
                                                 "alone": (n_objects,) pixels each object covers with every other
                                                          geometry removed (0 when it cannot reach the image),
                                                 "rgb": (H, W, 3) uint8 or None}}
    b.close()

Labels and rgb are in the orientation of the policy's recorded frames, at any size (the report converts pixel
counts to the policy image size by area). Objects: the task's entities (failure_analysis/tasks/<setting>/task.json
`semantic_entities`, all but the end effectors and the table; an entity the episode's
scene does not hold is left out), then the robot (one object per arm); --objects
NAME=PART+PART,... replaces the task's entities (parts in the simulator's own names, which `objects()` lists).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

SKIP_ROLES = ("end_effector",)


@dataclass
class Config:
    code: str                                   # the repository
    setting: str                                # e.g. mimicgen_coffee_act (task.json, backend defaults)
    cams: dict                                  # camera -> (H, W) of the policy image
    objects: str = ""                           # --objects override
    opts: dict = field(default_factory=dict)    # backend options (--opt key=value, run.json visibility.opts)
    sources: dict = field(default_factory=dict)  # {"demos": file, "runs": {label: [files]}} (the failure analysis's)
    work: str = ""                              # a scratch folder for this worker

    @property
    def task_json(self) -> Path:
        return Path(self.code) / "agent" / "failure_analysis" / "tasks" / self.setting / "task.json"


def task_entities(path: Path) -> dict:
    """{name: entity} of the task's measured entities, in task.json order."""
    if not Path(path).exists():
        return {}
    ents = json.loads(Path(path).read_text()).get("semantic_entities") or {}
    return {n: e for n, e in ents.items() if e.get("role") not in SKIP_ROLES and n != "table"}


def parse_objects(spec: str) -> dict:
    """NAME=PART+PART,NAME=PART -> {name: [parts]}"""
    out = {}
    for item in [x for x in (spec or "").split(",") if x.strip()]:
        n, _, parts = item.partition("=")
        out[n.strip()] = [p.strip() for p in parts.split("+") if p.strip()]
    return out


class Backend:
    name = "base"

    def __init__(self, cfg: Config):
        self.cfg = cfg

    def open(self, ep: dict) -> int:
        raise NotImplementedError

    def objects(self) -> tuple[list[str], list[list[str]], list[bool]]:
        raise NotImplementedError

    def render(self, t: int, rgb: bool = False) -> dict:
        raise NotImplementedError

    def close(self) -> None:
        pass


def load_scene_class(code: str, setting: str):
    """The failure analysis's Scene class of a setting (agent/failure_analysis/tasks/<setting>/scene.py and its
    sibling modules, loaded as modules of the failure_analysis package, where a workspace installs them)."""
    import importlib.util
    import sys
    agent = Path(code) / "agent"
    if str(agent) not in sys.path:
        sys.path.insert(0, str(agent))
    import failure_analysis  # noqa: F401  (the package the scene modules belong to)
    folder = agent / "failure_analysis" / "tasks" / setting
    files = sorted(p for p in folder.glob("*.py") if p.name != "scene.py") + [folder / "scene.py"]
    mod = None
    for f in files:
        name = f"failure_analysis.{f.stem}"
        spec = importlib.util.spec_from_file_location(name, f)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return mod.Scene


def write_sources(work: str, sources: dict) -> Path:
    """A run folder holding sources.json, as the failure analysis's scenes read it."""
    d = Path(work)
    d.mkdir(parents=True, exist_ok=True)
    (d / "sources.json").write_text(json.dumps(sources))
    return d
