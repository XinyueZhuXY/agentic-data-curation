#!/usr/bin/env python
"""Stream SimScale episodes into one LeRobot v3 dataset while they are collected (run by collect.py under LEROBOT_PYTHON).

    LEROBOT_PYTHON stream_to_lerobot.py OUT_DIR [--like REF_DIR] [--fps 30]     (PYTHONPATH = release root)
    stdin: one JSON line per episode, in dataset order: {"npz": episode_<seed>.npz}; {"finish": true} (or EOF) ends.

An episode file holds actions (T,14), state (T,14), top_rgb / left_rgb / right_rgb (T,240,320,3) uint8. Features:
observation.images.top / left / right at the stored 240x320, observation.state = state, action = actions, 30 fps,
AV1 (libsvtav1), task "Put the pot on the cooktop" (the same layout as policies/to_lerobot.py --cameras
top_rgb,left_rgb,right_rgb --size 0 --state-keys state --fps 30). With --like the feature metadata / fps / task are
copied from a reference dataset. Each episode file is deleted once saved.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent]
CAMS = {"top_rgb": "top", "left_rgb": "left", "right_rgb": "right"}
TASK = "Put the pot on the cooktop"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--like", default="")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--vcodec", default="libsvtav1")
    a = p.parse_args()
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    out = Path(a.out).resolve()
    if out.exists():
        shutil.rmtree(out)
    features = {f"observation.images.{c}": {"dtype": "video", "shape": (240, 320, 3), "names": ["height", "width", "channels"]}
                for c in CAMS.values()}
    features["observation.state"] = {"dtype": "float32", "shape": (14,), "names": None}
    features["action"] = {"dtype": "float32", "shape": (14,), "names": None}
    robot_type, fps, ref, task = None, a.fps, None, TASK
    if a.like:
        import pandas as pd
        like_tasks = list(pd.read_parquet(Path(a.like) / "meta" / "tasks.parquet").index)
        ref = json.loads((Path(a.like) / "meta" / "info.json").read_text())
        robot_type, fps = ref.get("robot_type"), int(ref["fps"])
        if len(like_tasks) == 1:
            task = like_tasks[0]
        for k, ft in features.items():
            rft = ref["features"][k]
            if list(rft["shape"]) != list(ft["shape"]) or rft["dtype"] != ft["dtype"]:
                raise SystemExit(f"--like: {k} is {ft['dtype']} {ft['shape']}, reference {rft['dtype']} {rft['shape']}")
            ft["names"] = rft["names"]
    ds = LeRobotDataset.create(repo_id=f"local/{out.name}", fps=fps, features=features, root=out, use_videos=True,
                               image_writer_threads=8, vcodec=a.vcodec, robot_type=robot_type)
    t0, n_eps, n_frames, sources = time.time(), 0, 0, []
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        if msg.get("finish"):
            break
        src = Path(msg["npz"])
        z = np.load(src)
        action, state = z["actions"].astype(np.float32), z["state"].astype(np.float32)
        frames = {k: z[k] for k in CAMS}
        T = len(action)
        assert len(state) == T and all(len(v) == T for v in frames.values()), (src, T)
        for t in range(T):
            fr = {f"observation.images.{c}": np.ascontiguousarray(frames[k][t]) for k, c in CAMS.items()}
            fr["observation.state"] = state[t]
            fr["action"] = action[t]
            fr["task"] = task
            ds.add_frame(fr)
        ds.save_episode()
        n_eps += 1
        n_frames += T
        sources.append(src.name)
        del z, frames
        src.unlink(missing_ok=True)
        print(f"[stream_to_lerobot] episode {n_eps}: {src.name} T={T} ({time.time() - t0:.0f}s)", flush=True)
    if n_eps == 0:
        raise SystemExit("no episodes")
    ds.finalize()
    if ref is not None:      # as policies/to_lerobot.py --like: per-feature metadata identical to the reference
        info_path = out / "meta" / "info.json"
        info = json.loads(info_path.read_text())
        for k, rft in ref["features"].items():
            if k in info["features"]:
                info["features"][k] = rft
        info["fps"] = ref["fps"]
        info["robot_type"] = ref.get("robot_type")
        info_path.write_text(json.dumps(info, indent=4))
    (out / "dataset_meta.json").write_text(json.dumps(
        {"sources": sources, "cameras": CAMS, "size": None, "state_keys": ["state"], "tasks": [task], "fps": fps,
         "episodes": n_eps, "frames": n_frames, "converter": "benchmarks/yamlab/stream_to_lerobot.py"}, indent=2))
    print(f"wrote {out}: {n_eps} episodes, {n_frames} frames in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
