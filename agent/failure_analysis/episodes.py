"""Loading: demos and policy runs as Episode objects.

An Episode is one recorded run (privileged code or policy) with per-frame entity tracks and per-stage
completion times. Completion = the stage's predicate holds for SUSTAIN consecutive frames
(`done_at[stage]` is the first frame of that run); stages complete in order, and a run's last stage
falls back to its final frame when the run is marked successful (so do any stages still open in a successful run). Privileged code behaviour labels (the
graph node, code skill, or controller state active at each frame) ride along in the demo file.
"""
from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np

from .tracks import load_tracks
from .features import PhysicalStateTracks

SUSTAIN = 5


class Episode:
    def __init__(self, name: str, group: h5py.Group, stages: list[str]):
        self.name = name
        self.success = bool(group.attrs.get("success", True))
        self.seed = int(group.attrs.get("seed", -1))
        self.tracks_raw = load_tracks(group)
        flags = group["stage_flags"][()].astype(bool)
        self.T = len(flags)
        self.stages = stages
        self.done_at: dict[str, int] = {}
        self._features = {}          # per-stage compiled feature cache (pure function of the episode)
        prev = 0
        for k, stage in enumerate(stages):
            col = flags[:, k]
            hit = None
            for t in range(prev, self.T - SUSTAIN + 1):
                if col[t:t + SUSTAIN].all():
                    hit = t
                    break
            if hit is None and k == len(stages) - 1 and self.success:
                hit = self.T - 1
            if hit is None:
                break
            self.done_at[stage] = hit
            prev = hit
        if self.success:
            # A successful run has completed every stage: stages still open (a demo recorded up to its first
            # successful step can end inside a privileged code node, e.g. Transport's payload_place.release) close at
            # the final frame, like the last stage above.
            for stage in stages[len(self.done_at):]:
                self.done_at[stage] = self.T - 1

    def stalled_stage(self) -> str | None:
        for stage in self.stages:
            if stage not in self.done_at:
                return stage
        return None

    def tracks(self) -> PhysicalStateTracks:
        r = self.tracks_raw
        return PhysicalStateTracks(positions=r["positions"], rotations=r["rotations"],
                                   scalars=r["scalars"], booleans=r["booleans"])

    def stage_window(self, s: str) -> tuple[int, int]:
        """[previous stage's completion, this stage's completion (or the last frame)], inclusive."""
        k = self.stages.index(s)
        a = self.done_at[self.stages[k - 1]] if k and self.stages[k - 1] in self.done_at else 0
        return a, self.done_at.get(s, self.T - 1)


def load_demos_of_code(path: Path, stages: list[str], n: int = 300):
    """Complete demos, ordered by their demo index; split fit / calibration / held-out-check."""
    eps = []
    for f in sorted(Path(path).glob("shard_*.hdf5")):
        with h5py.File(f, "r") as h:
            for key in h.keys():
                eps.append(Episode(f"demo_{key}", h[key], stages))
    idx = lambda e: int(e.name.rsplit("_", 1)[-1]) if e.name.rsplit("_", 1)[-1].isdigit() else e.seed
    demos = sorted((e for e in eps if len(e.done_at) == len(stages)), key=idx)[:n]
    return demos[:200], demos[200:260], demos[260:300]


def iter_policy_runs(spec: str, stages: list[str]):
    """spec = 'LABEL=DIR'; yields (label, Episode, raw simulator states or None) per recorded run."""
    lab, d = spec.split("=", 1)
    for f in sorted(Path(d).glob("shard_*.hdf5")):
        with h5py.File(f, "r") as h:
            for k in h:
                g = h[k]
                yield lab, Episode(k, g, stages), g["states"][()] if "states" in g else None


def load_behaviour_labels(path: Path | None) -> dict[int, tuple[np.ndarray, list[str]]]:
    """seed -> (per-frame behaviour index, behaviour names) from the demo file."""
    out = {}
    if not path or not Path(path).exists():
        return out
    with h5py.File(path, "r") as h:
        grp = h["data"] if "data" in h else h
        for k in grp:
            g = grp[k]
            if "node_index" not in g and "step_index" not in g:
                continue
            out[int(g.attrs["seed"])] = (g["node_index" if "node_index" in g else "step_index"][()], json.loads(g.attrs["node_names" if "node_names" in g.attrs else "step_names"]))
    return out
