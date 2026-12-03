"""Shared pieces for benchmark eval scripts that roll out LeRobot policies in parallel.

Each worker process loads its own copy of the policy (on --device) and runs a slice of the episodes.
"""

from __future__ import annotations

import json
import os
import time
from multiprocessing import get_context
from pathlib import Path


def split(items: list, k: int) -> list[list]:
    k = max(1, min(k, len(items)))
    return [items[i::k] for i in range(k)]


def run_pool(worker, jobs: list, workers: int) -> list:
    """worker(job) -> list of per-episode dicts; jobs are already split per worker.
    Workers inherit OMP/MKL thread caps of 1 (set here before spawning)."""
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    if workers <= 1 or len(jobs) == 1:
        return [r for job in jobs for r in worker(job)]
    with get_context("spawn").Pool(len(jobs)) as pool:
        return [r for part in pool.map(worker, jobs) for r in part]


def save_video(frames, path: Path, fps: int) -> None:
    import imageio.v2 as imageio
    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(str(path), frames, fps=fps, codec="libx264", quality=7, macro_block_size=8)


def write_result(out: str | Path, *, benchmark: str, task: str, arch: str, ckpt: str, split_name: str,
                 per_episode: list[dict], condition: str, data: str, extra: dict | None = None) -> dict:
    per_episode = sorted(per_episode, key=lambda e: e["seed"])
    n = len(per_episode)
    succ = sum(bool(e["success"]) for e in per_episode)
    result = {"benchmark": benchmark, "task": task, "arch": arch, "ckpt": str(ckpt), "split": split_name,
              "n": n, "success": round(succ / max(n, 1), 4), "successes": succ,
              "seeds": [e["seed"] for e in per_episode], "per_episode": per_episode,
              "condition": condition, "data": data, "date": time.strftime("%Y-%m-%d"),
              "host": os.uname().nodename}
    if extra:
        result.update(extra)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    return result
