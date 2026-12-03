"""ManiSkill trajectory file (replay_trajectory layout, obs_mode rgb) -> robomimic-layout demo.hdf5.

    python -m benchmarks.maniskill.ms3_to_demo TRAJ.h5 OUT/demo.hdf5 [--max-demos N]

Input: traj_<i>/{actions [T,7], obs/agent/{qpos,qvel} [T+1], obs/extra/tcp_pose [T+1],
obs/sensor_data/<cam>/rgb [T+1,128,128,3], env_states/...}, plus the .json beside it (episode_seed, env_info); written by
ManiSkill's replay_trajectory (`-c pd_ee_delta_pose -o rgb --save-traj`) or by render_states.py.

Output:
  data/demo_<k>/actions              [T,7] float32  normalized pd_ee_delta_pose actions, unchanged
  data/demo_<k>/obs/<cam>_image      [T,128,128,3] uint8 (every camera of the source; LiftPegUpright: base_camera)
  data/demo_<k>/obs/{qpos,qvel}      [T,9] float32; obs/tcp_pose [T,7]
  data/demo_<k>/states               [T,D] float32  env_states flattened (actors then articulations, sorted names)
  data/demo_<k>/final_state          [D] float32    the state after the last action
  attrs: seed (episode_seed), source_traj, num_samples=T; data attrs env_args (JSON env_id/env_kwargs/max_episode_steps)
The policy's state is qpos|qvel|tcp_pose (25-D), the state ManiSkill's own baselines flatten for obs_mode rgb. Frame t
pairs obs[t] with actions[t] (the last obs, after the final action, is dropped). Episodes in source order.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

def flat_states(g: h5py.Group) -> np.ndarray:
    parts = []
    for kind in ("actors", "articulations"):
        if kind in g:
            for name in sorted(g[kind].keys()):
                parts.append(g[kind][name][()].astype(np.float32))
    return np.concatenate(parts, 1)


def convert(src: Path, out: Path, eps: list[dict], per_demo=None) -> list[int]:
    """Write OUT (layout above) from the replayed file SRC: one demo per entry of eps (episodes of SRC's json), in that
    order. per_demo(k, episode, group) may add datasets/attrs to demo_k (collect.py: GaP node labels). -> lengths."""
    out.parent.mkdir(parents=True, exist_ok=True)
    env_info = json.loads(src.with_suffix(".json").read_text())["env_info"]
    lens = []
    with h5py.File(src, "r") as f, h5py.File(out, "w") as g:
        data = g.create_group("data")
        data.attrs["env_args"] = json.dumps({"env_id": env_info["env_id"], "env_kwargs": env_info["env_kwargs"],
                                             "max_episode_steps": env_info.get("max_episode_steps")})
        data.attrs["source"] = src.name
        for k, e in enumerate(eps):
            t = f[f"traj_{e['episode_id']}"]
            act = t["actions"][()].astype(np.float32)
            T = len(act)
            d = data.create_group(f"demo_{k}")
            d.create_dataset("actions", data=act)
            o = d.create_group("obs")
            for c in sorted(t["obs/sensor_data"].keys()):
                rgb = t["obs/sensor_data"][c]["rgb"][()]
                assert rgb.shape == (T + 1, 128, 128, 3) and rgb.dtype == np.uint8, (e, c, rgb.shape)
                o.create_dataset(f"{c}_image", data=rgb[:T], chunks=(1, 128, 128, 3), compression="lzf")
            for key, path in (("qpos", "obs/agent/qpos"), ("qvel", "obs/agent/qvel"), ("tcp_pose", "obs/extra/tcp_pose")):
                x = t[path][()].astype(np.float32)
                assert len(x) == T + 1, (e, key, x.shape)
                o.create_dataset(key, data=x[:T])
            if "env_states" in t:
                st = flat_states(t["env_states"])
                d.create_dataset("states", data=st[:T])
                d.create_dataset("final_state", data=st[-1])
            d.attrs["seed"] = int(e.get("episode_seed", e.get("reset_kwargs", {}).get("seed", -1)))
            d.attrs["source_traj"] = int(e["episode_id"])
            d.attrs["num_samples"] = T
            if per_demo is not None:
                per_demo(k, e, d)
            lens.append(T)
        data.attrs["total"] = int(sum(lens))
    return lens


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("src")
    p.add_argument("out")
    p.add_argument("--max-demos", type=int, default=0)
    a = p.parse_args()
    src = Path(a.src)
    meta = json.loads(src.with_suffix(".json").read_text())
    eps = sorted(meta["episodes"], key=lambda e: e["episode_id"])
    if a.max_demos:
        eps = eps[: a.max_demos]
    out = Path(a.out)
    lens = convert(src, out, eps)
    print(f"wrote {out}: {len(lens)} demos, {sum(lens)} frames, length mean {np.mean(lens):.1f} min {min(lens)} max {max(lens)}")


if __name__ == "__main__":
    main()
