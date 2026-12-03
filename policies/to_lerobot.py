#!/usr/bin/env python
"""robomimic HDF5 -> LeRobot v3 dataset (for the image policies DP and SmolVLA).

    policies/to_lerobot.py IN.hdf5[,IN2.hdf5 ...] OUT_DIR --cameras agentview_rgb,eye_in_hand_rgb --size 224

Input layout (robomimic / LIBERO / our collect.py): data/demo_i/{actions, obs/<key>, states}, attrs
env_args (JSON). Each obs camera key becomes ``observation.images.<name>`` where name is the key with a
trailing ``_rgb`` / ``_image`` removed; ``--state-keys`` are concatenated into ``observation.state``;
``actions`` becomes ``action``. Every frame gets a language ``task`` string: ``--task``, else the
file's ``problem_info.language_instruction`` (LIBERO), else ``env_args.env_name``.

Options:
  --size 224 | 128x160 | 0     resize frames (square, HxW, or 0 = keep native)
  --rot180                     rotate frames 180 deg (LIBERO HDF5 frames are stored upside down;
                               benchmarks/libero/env.py returns upright frames)
  --task-onehot                append a one-hot of the input file index (file order = task id) to
                               observation.state, for policies without language input (DP)
  --fps 20                     control rate written to the dataset
Writes OUT_DIR/dataset_meta.json with the sources, camera map, state layout and task list.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import time
from pathlib import Path

import h5py
import numpy as np
# policies/lerobot/ would shadow the real `lerobot` package when this file runs as a script
sys.path[:] = [p for p in sys.path if Path(p or '.').resolve() != Path(__file__).resolve().parent]

ROBOMIMIC_STATE = ["robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos"]


RENAME: dict[str, str] = {}


def cam_name(key: str) -> str:
    if key in RENAME:
        return RENAME[key]
    return re.sub(r"(_rgb|_image)$", "", key)


def parse_size(s: str):
    if s in ("0", "", "native"):
        return None
    if "x" in s:
        h, w = s.split("x")
        return int(h), int(w)
    return int(s), int(s)


def demo_keys(f: h5py.File) -> list[str]:
    return sorted(f["data"].keys(), key=lambda k: int(k.split("_")[-1]))


def file_task(f: h5py.File, override: str | None, like_tasks: list[str] | None = None) -> str:
    if override:
        return override
    if like_tasks and len(like_tasks) == 1:     # single-task reference (ALOHA): use its exact task string
        return like_tasks[0]
    attrs = f["data"].attrs
    if "problem_info" in attrs:
        info = json.loads(attrs["problem_info"])
        if info.get("language_instruction"):
            return str(info["language_instruction"]).strip()
    if "env_args" in attrs:
        return str(json.loads(attrs["env_args"]).get("env_name", "task"))
    return "task"


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("inputs")
    p.add_argument("out")
    p.add_argument("--cameras", default=None, help="obs keys, comma separated (default: every uint8 HxWx3 key)")
    p.add_argument("--size", default="224")
    p.add_argument("--state-keys", default=None, help="obs keys for observation.state (default: robomimic eef pos/quat/gripper)")
    p.add_argument("--rename", default="", help="obs_key:camera_name,... (e.g. LIBERO: agentview_rgb:image,eye_in_hand_rgb:image2)")
    p.add_argument("--fps", type=int, default=20)
    p.add_argument("--task", default=None)
    p.add_argument("--rot180", action="store_true")
    p.add_argument("--task-onehot", action="store_true")
    p.add_argument("--like", default=None, help="reference LeRobot dataset dir: copy its feature names, robot_type and fps "
                   "so the output can be merged with it (e.g. the official LIBERO LeRobot dataset)")
    p.add_argument("--repo-id", default=None)
    p.add_argument("--max-demos", type=int, default=0, help="per input file (0 = all)")
    p.add_argument("--vcodec", default="libsvtav1")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args(argv)
    RENAME.update(dict(x.split(":", 1) for x in args.rename.split(",") if x))

    import cv2
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    inputs = [Path(x).expanduser().resolve() for x in args.inputs.split(",") if x]
    out = Path(args.out).expanduser().resolve()
    if out.exists():
        if not args.overwrite:
            raise SystemExit(f"{out} exists (use --overwrite)")
        shutil.rmtree(out)
    size = parse_size(args.size)

    with h5py.File(inputs[0], "r") as f:
        d0 = f["data"][demo_keys(f)[0]]
        obs_keys = list(d0["obs"].keys())
        cameras = args.cameras.split(",") if args.cameras else [
            k for k in obs_keys if d0["obs"][k].dtype == np.uint8 and d0["obs"][k].ndim == 4]
        state_keys = args.state_keys.split(",") if args.state_keys else [k for k in ROBOMIMIC_STATE if k in obs_keys]
        if not state_keys:
            raise SystemExit(f"no state keys found; pass --state-keys (obs keys: {obs_keys})")
        native = {c: d0["obs"][c].shape[1:3] for c in cameras}
        state_dim = sum(int(np.prod(d0["obs"][k].shape[1:])) for k in state_keys)
        action_dim = int(d0["actions"].shape[1])
    n_tasks = len(inputs)
    if args.task_onehot:
        state_dim += n_tasks

    features = {}
    for c in cameras:
        h, w = size if size else native[c]
        features[f"observation.images.{cam_name(c)}"] = {
            "dtype": "video", "shape": (h, w, 3), "names": ["height", "width", "channels"]}
    features["observation.state"] = {"dtype": "float32", "shape": (state_dim,), "names": None}
    features["action"] = {"dtype": "float32", "shape": (action_dim,), "names": None}

    robot_type, like_tasks = None, None
    if args.like:
        import pandas as pd
        like_tasks = list(pd.read_parquet(Path(args.like) / "meta" / "tasks.parquet").index)
        ref = json.loads((Path(args.like) / "meta" / "info.json").read_text())
        robot_type, args.fps = ref.get("robot_type"), int(ref["fps"])
        for k, ft in features.items():
            if k not in ref["features"]:
                raise SystemExit(f"--like: {k} not in reference features {list(ref['features'])}")
            rft = ref["features"][k]
            if list(rft["shape"]) != list(ft["shape"]) or rft["dtype"] != ft["dtype"]:
                raise SystemExit(f"--like: {k} is {ft['dtype']} {ft['shape']}, reference {rft['dtype']} {rft['shape']}")
            ft["names"] = rft["names"]
        if "next.done" in ref["features"]:          # e.g. the official ALOHA sets: True on each episode's last frame
            features["next.done"] = {"dtype": "bool", "shape": (1,), "names": None}
        missing = set(ref["features"]) - set(features) - {"timestamp", "frame_index", "episode_index", "index", "task_index"}
        if missing:
            raise SystemExit(f"--like: reference has features this conversion does not produce: {sorted(missing)}")
    repo_id = args.repo_id or f"local/{out.name}"
    ds = LeRobotDataset.create(repo_id=repo_id, fps=args.fps, features=features, root=out, use_videos=True,
                               image_writer_threads=8, vcodec=args.vcodec, robot_type=robot_type)
    t0 = time.time()
    tasks, n_eps, n_frames = [], 0, 0
    for ti, path in enumerate(inputs):
        with h5py.File(path, "r") as f:
            task = file_task(f, args.task, like_tasks)
            tasks.append(task)
            keys = demo_keys(f)
            if args.max_demos:
                keys = keys[: args.max_demos]
            onehot = np.eye(n_tasks, dtype=np.float32)[ti]
            for k in keys:
                g = f["data"][k]
                if "language" in g.attrs:   # multi-task files (benchmarks/libero/collect.py libero_10): per-demo task
                    task = str(g.attrs["language"])
                    if task not in tasks:
                        tasks.append(task)
                actions = g["actions"][()].astype(np.float32)
                state = np.concatenate([g["obs"][s][()].reshape(len(actions), -1) for s in state_keys], 1)
                state = state.astype(np.float32)
                frames = {c: g["obs"][c][()] for c in cameras}
                for t in range(len(actions)):
                    frame = {}
                    for c in cameras:
                        img = frames[c][t]
                        if args.rot180:
                            img = img[::-1, ::-1]
                        if size and img.shape[:2] != size:
                            img = cv2.resize(img, (size[1], size[0]), interpolation=cv2.INTER_AREA)
                        frame[f"observation.images.{cam_name(c)}"] = np.ascontiguousarray(img)
                    st = state[t]
                    if args.task_onehot:
                        st = np.concatenate([st, onehot])
                    frame["observation.state"] = st
                    frame["action"] = actions[t]
                    if "next.done" in features:
                        frame["next.done"] = np.array([t == len(actions) - 1], dtype=bool)
                    frame["task"] = task
                    ds.add_frame(frame)
                ds.save_episode()
                n_eps += 1
                n_frames += len(actions)
            print(f"[{ti + 1}/{n_tasks}] {path.name}: {len(keys)} demos, task={task!r} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    ds.finalize()
    if args.like:
        # Make every feature's metadata identical to the reference (per-feature "fps", "video_info" vs "info", ...)
        # so lerobot's aggregate_datasets accepts the pair; first check the encoded videos agree with it.
        info_path = out / "meta" / "info.json"
        info = json.loads(info_path.read_text())
        for k, rft in ref["features"].items():
            ours = info["features"].get(k)
            if ours is None:
                continue
            if rft["dtype"] == "video":
                mine = ours.get("info") or ours.get("video_info") or {}
                theirs = rft.get("info") or rft.get("video_info") or {}
                for key in ("video.codec", "video.pix_fmt", "video.fps"):
                    if key not in mine or key not in theirs:
                        continue
                    a, b = mine[key], theirs[key]
                    same = float(a) == float(b) if key == "video.fps" else a == b
                    if not same:
                        raise SystemExit(f"--like: {k} {key} is {a}, reference {b}")
            info["features"][k] = rft
        info["fps"] = ref["fps"]
        info["robot_type"] = ref.get("robot_type")
        info_path.write_text(json.dumps(info, indent=4))
    meta = {"sources": [str(x) for x in inputs], "cameras": {c: cam_name(c) for c in cameras},
            "size": list(size) if size else None, "rot180": args.rot180, "state_keys": state_keys,
            "task_onehot": args.task_onehot, "tasks": tasks, "fps": args.fps, "episodes": n_eps,
            "frames": n_frames, "date": time.strftime("%Y-%m-%d")}
    (out / "dataset_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {out}: {n_eps} episodes, {n_frames} frames in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
