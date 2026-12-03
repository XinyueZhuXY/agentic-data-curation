"""Held-out scene files (evaluation/heldout_scenes/<setting>.npz): the exact held-out scenes of a setting.

Every file holds
  seeds      int64 [N]   the scene seeds (episode i of the held-out split uses seeds[i])
  meta       str         JSON: setting, benchmark, task, simulator versions, horizon, success criterion,
                         actions per chunk, how the seeds were chosen, and the layout of the arrays below
plus benchmark-specific arrays describing the initial state of every scene (e.g. `states`, the flat simulator
state after the seeded reset, and `model_xml_sha256`). `--scenes FILE` on a benchmark's eval.py runs the file's
scenes in order: each episode is reset with its seed, the initial state is compared with the stored one
(`scene_match` per episode) and, where the simulator allows it, the stored state is restored when they differ, so
the scenes stay exact on other simulator builds.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
DIR = REPO / "evaluation" / "heldout_scenes"


def save(path, seeds, meta: dict, **arrays) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = {"seeds": np.asarray(seeds, dtype=np.int64), "meta": np.array(json.dumps(meta, indent=1))}
    for k, v in arrays.items():
        out[k] = np.asarray(v)
    np.savez_compressed(path, **out)
    return path


def load(path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    d["meta"] = json.loads(str(d["meta"]))
    return d


def select(scenes: dict, start: int, n: int | None) -> list[int]:
    """Indices of the episodes to run: --start / --n index into the file's scenes."""
    total = len(scenes["seeds"])
    n = total - start if n is None else n
    if start < 0 or start + n > total:
        raise SystemExit(f"the scene file has {total} scenes (asked {start}..{start + n - 1})")
    return list(range(start, start + n))


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def default_path(setting: str) -> Path:
    return DIR / f"{setting}.npz"
