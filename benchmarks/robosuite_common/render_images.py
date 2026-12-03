#!/usr/bin/env python3
"""Add rendered camera images to a robomimic-layout HDF5 by replaying its simulator states
(what robomimic's dataset_states_to_obs.py does; that script's camera-info code does not run on robosuite 1.5).

    python -m benchmarks.robosuite_common.render_images --bench robomimic --task square \
        --src low_dim_v15.hdf5 --out image_84_v15.hdf5 --size 84 --cameras agentview robot0_eye_in_hand --workers 8

Output: the source file (actions, states, rewards, dones, low-dim obs, attrs) plus obs/<camera>_image
(uint8 HxWx3, the image at each recorded state, same orientation as robomimic's datasets). gzip-compressed.
Set MUJOCO_GL=egl and CUDA_VISIBLE_DEVICES for GPU rendering.
"""
import argparse
import importlib
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import h5py
import numpy as np

REPO = Path(__file__).resolve().parents[2]


def _worker(job):
    bench, task, src, demos, cams, size, part = job
    sys.path.insert(0, str(REPO))
    env = importlib.import_module(f"benchmarks.{bench}.env").make_env(task, obs="image", cameras=cams, size=size)
    with h5py.File(src, "r") as fi, h5py.File(part, "w") as fo:
        for d in demos:
            states = fi[f"data/{d}/states"][:]
            model = fi[f"data/{d}"].attrs.get("model_file")
            if model is not None:  # rebuild the episode's model first, as dataset_states_to_obs does
                env._rm.reset()
                env._rm.reset_to({"states": states[0], "model": model})
            imgs = {c: np.zeros((len(states), size, size, 3), np.uint8) for c in cams}
            for t, s in enumerate(states):
                env.set_state(s)
                o = env.observation()
                for c in cams:
                    imgs[c][t] = o[f"{c}_image"]
            for c in cams:
                fo.create_dataset(f"{d}/{c}_image", data=imgs[c], compression="gzip", chunks=(1, size, size, 3))
    return part


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bench", required=True)
    p.add_argument("--task", required=True)
    p.add_argument("--src", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--size", type=int, default=84)
    p.add_argument("--cameras", nargs="+", required=True)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    t0 = time.time()
    with h5py.File(a.src, "r") as f:
        demos = sorted(f["data"], key=lambda s: int(s.split("_")[-1]))
    W = max(1, min(a.workers, len(demos)))
    parts = [f"{a.out}.part{i}" for i in range(W)]
    jobs = [(a.bench, a.task, a.src, demos[i::W], a.cameras, a.size, parts[i]) for i in range(W)]
    with mp.get_context("spawn").Pool(W) as pool:
        pool.map(_worker, jobs)
    tmp = a.out + ".tmp"
    with h5py.File(a.src, "r") as fi, h5py.File(tmp, "w") as fo:
        for k in fi:
            fi.copy(fi[k], fo, k)
        for k, v in fi.attrs.items():
            fo.attrs[k] = v
        for part in parts:
            with h5py.File(part, "r") as fp:
                for d in fp:
                    for k in fp[d]:
                        fp.copy(fp[d][k], fo[f"data/{d}/obs"], k)
            os.remove(part)
        fo["data"].attrs["rendered"] = f"{a.size}px {a.cameras} from states by render_images.py"
    os.replace(tmp, a.out)
    print(f"wrote {a.out} ({os.path.getsize(a.out) / 1e9:.2f} GB, {len(demos)} demos, {(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
