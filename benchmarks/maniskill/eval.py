#!/usr/bin/env python
"""Evaluate an ACT checkpoint on ManiSkill3 LiftPegUpright-v1 over seeded scenes.

    python -m benchmarks.maniskill.eval --task lift_peg_upright --arch act --ckpt RUN_DIR|CHECKPOINT.pt [--step S]
        --split dev|heldout --n N [--start 0] [--workers W] [--n-action-steps K] [--record R] --out RESULT.json

One CPU-PhysX env per worker process: gym.make("LiftPegUpright-v1", obs_mode="rgb", control_mode="pd_ee_delta_pose",
render_mode="rgb_array", reward_mode="sparse", sensor and human-render shader "default", sim_backend="cpu",
max_episode_steps=100); env.reset(seed), then 100 policy steps (terminations ignored). success = the env's
info["success"] at any step (headline); success_at_end is also reported. The policy sees base_camera RGB 128x128 and
state qpos|qvel|tcp_pose (25-D) and returns the normalized pd_ee_delta_pose action. It runs in a server process per
worker (act_server.py, interpreter ACT_PYTHON or the current one) on the visible GPU, reset and seeded with the scene
seed at every episode, so results do not depend on how scenes are spread over workers.

Scenes: dev = seed 1,000,000 + start + i; heldout = seed 185,900,000 + start + i (200 scenes, start + n <= 200).
--ckpt: a checkpoint file, or a run folder of policies/act/train.py (checkpoints/last.pt; with --step S the
checkpoint of training step S, train/model_epoch_<S / steps_per_epoch>.pt).
--n-action-steps K: actions executed per predicted chunk (1..40, recipe default 20).
Records (dev split only; the held-out split keeps no records): EVERY episode is stored low-dimensionally for the
failure analysis in <out dir>/rollouts/shard_<pid>.hdf5, group ep_<seed>: states [H+1,57] (flat simulator state),
actions [H,7], attrs seed, success, success_at_end, steps. --record R: the first R also keep
obs/base_camera_image [H+1] (JPEG bytes). Each worker writes rollouts/tmp_shard_<pid>.part, renamed to
shard_<pid>.hdf5 when the eval ends (a reader never sees a half-written shard).
--scenes FILE: run the scenes of a held-out scene file (evaluation/heldout_scenes/maniskill_lift_peg_upright_act.npz): reset with
the file's seed, compare env.get_state() with the stored one (`scene_match`) and restore it if it differs.
--export-scenes FILE: write that file for the split's scenes (no policy needed).
"""
from __future__ import annotations

import argparse
import io
import json
import multiprocessing as mp
import os
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
HELDOUT_N = 200
DEV_BASE = 1_000_000
ENV_KWARGS = dict(obs_mode="rgb", control_mode="pd_ee_delta_pose", render_mode="rgb_array", reward_mode="sparse",
                  sensor_configs=dict(shader_pack="default"), human_render_camera_configs=dict(shader_pack="default"),
                  sim_backend="cpu")
TASKS = {
    "lift_peg_upright": dict(env_id="LiftPegUpright-v1", horizon=100, test_base=185_900_000,
                             reserved=(185_000_000, 186_000_000), nas_max=40),
}
_W: dict = {}


def scenes(task: dict, split: str, start: int, n: int) -> list[int]:
    if start < 0 or n < 1:
        raise SystemExit("--start >= 0, --n >= 1")
    if split == "heldout":
        if start + n > HELDOUT_N:
            raise SystemExit(f"the held-out split has {HELDOUT_N} scenes")
        return [task["test_base"] + start + i for i in range(n)]
    if split == "dev":
        seeds = [DEV_BASE + start + i for i in range(n)]
        if seeds[0] < task["reserved"][1] and seeds[-1] >= task["reserved"][0]:
            raise SystemExit("those development scenes are reserved: choose another --start")
        return seeds
    raise SystemExit("--split heldout|dev")


def _np(x):
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


def make_env(env_id: str, horizon: int):
    import gymnasium as gym
    import mani_skill.envs  # noqa: F401
    return gym.make(env_id, max_episode_steps=horizon, **ENV_KWARGS)


def policy_obs(obs):
    images = {c: _np(d["rgb"])[0].astype(np.uint8) for c, d in obs["sensor_data"].items()}
    state = np.concatenate([_np(obs["agent"]["qpos"])[0], _np(obs["agent"]["qvel"])[0],
                            _np(obs["extra"]["tcp_pose"])[0]]).astype(np.float32)
    return images, state


def flat_state(u) -> np.ndarray:
    """Env state as the demos store it (ms3_to_demo.flat_states): actors then articulations, names sorted."""
    sd = u.get_state_dict()
    parts = []
    for kind in ("actors", "articulations"):
        for name in sorted(sd.get(kind, {})):
            parts.append(_np(sd[kind][name])[0].astype(np.float32))
    return np.concatenate(parts)


class Server:
    """A policy server subprocess (act_server.py) speaking length-prefixed npz messages."""

    def __init__(self, ckpt, py):
        env = dict(os.environ, PYTHONPATH=str(REPO), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", HF_HUB_OFFLINE="1")
        self.p = subprocess.Popen([py, str(HERE / "act_server.py"), str(ckpt)], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, env=env)
        self.info = self._read()

    def _read(self):
        head = self.p.stdout.read(8)
        if len(head) < 8:
            raise RuntimeError("policy server died")
        (n,) = struct.unpack("<Q", head)
        return dict(np.load(io.BytesIO(self.p.stdout.read(n)), allow_pickle=False))

    def call(self, **arrays):
        buf = io.BytesIO()
        np.savez(buf, **arrays)
        b = buf.getvalue()
        self.p.stdin.write(struct.pack("<Q", len(b)) + b)
        self.p.stdin.flush()
        return self._read()


def _init(cfg: dict) -> None:
    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    _W.update(env=make_env(cfg["env_id"], cfg["horizon"]), srv=Server(cfg["ckpt"], cfg["policy_python"]), cfg=cfg)


def _episode(job) -> dict:
    seed, lowdim, record, ref = job   # lowdim: keep states/actions (every dev episode); record: also the frames
    env, srv, cfg = _W["env"], _W["srv"], _W["cfg"]
    H = cfg["horizon"]
    t0 = time.time()
    obs, _ = env.reset(seed=seed)
    match = None
    if ref is not None:   # --scenes: the stored initial env state of this scene
        cur = _np(env.unwrapped.get_state()).reshape(-1)
        match = bool(cur.shape == ref.shape and np.allclose(cur, ref, rtol=0, atol=1e-6))
        if not match:
            import torch
            env.unwrapped.set_state(torch.as_tensor(ref[None], dtype=torch.float32))
            obs = env.unwrapped.get_obs()
    srv.call(cmd=np.array("reset"), seed=np.array(seed, dtype=np.int64))
    once, succ, first = False, False, -1
    rec = {"states": [], "actions": [], "cams": {}} if (lowdim or record) else None
    for t in range(H):
        images, state = policy_obs(obs)
        if rec is not None:
            rec["states"].append(flat_state(env.unwrapped))
            if record:
                for c in images:
                    rec["cams"].setdefault(c, []).append(images[c])
        a = srv.call(cmd=np.array("act"), state=state, **images)["action"]
        if rec is not None:
            rec["actions"].append(np.asarray(a, dtype=np.float32))
        obs, _, _, _, info = env.step(a)
        succ = bool(_np(info["success"]).reshape(-1)[0])
        if succ and not once:
            once, first = True, t + 1
    row = {"seed": int(seed), "success": once, "success_at_end": succ, "first_success_step": first,
           "steps": H, "seconds": round(time.time() - t0, 1)}
    if match is not None:
        row["scene_match"] = match
    if rec is not None:
        import cv2
        import h5py
        images, _ = policy_obs(obs)
        rec["states"].append(flat_state(env.unwrapped))
        if record:
            for c in images:
                rec["cams"][c].append(images[c])
        d = Path(cfg["rollouts"])
        d.mkdir(parents=True, exist_ok=True)
        with h5py.File(d / f"tmp_shard_{os.getpid()}.part", "a") as h:   # renamed to shard_<pid>.hdf5 by main()
            g = h.create_group(f"ep_{seed}")
            g.create_dataset("states", data=np.stack(rec["states"]))
            g.create_dataset("actions", data=np.stack(rec["actions"]))
            for c in rec["cams"]:
                jpg = [cv2.imencode(".jpg", np.ascontiguousarray(im[:, :, ::-1]), [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
                       for im in rec["cams"][c]]
                ds = g.create_dataset(f"obs/{c}_image", (len(jpg),), dtype=h5py.vlen_dtype(np.uint8))
                for t, b in enumerate(jpg):
                    ds[t] = np.frombuffer(b, np.uint8)
            g.attrs.update(seed=int(seed), success=once, success_at_end=succ, steps=H)
        row["recorded"] = "frames" if record else "lowdim"
    return row


def resolve_ckpt(ckpt: str, step: int) -> Path:
    p = Path(ckpt).expanduser().resolve()
    if p.is_file():
        return p
    if step:
        spe = 100
        meta = p / "policy.json"
        if meta.is_file():
            spe = int(json.loads(meta.read_text()).get("recipe", {}).get("args", {}).get("steps_per_epoch", spe))
        f = p / "train" / f"model_epoch_{step // spe}.pt"
    else:
        f = p / "checkpoints" / "last.pt"
    if not f.is_file():
        raise SystemExit(f"no checkpoint {f}")
    return f


def export_scenes(task: dict, seeds: list[int], out: str) -> None:
    """env.get_state() (ManiSkill's flat state, accepted by set_state), the demo-layout flat state and the peg pose
    right after env.reset(seed) of every scene."""
    sys.path.insert(0, str(REPO))
    from benchmarks import scenes as S
    import importlib.metadata
    import mani_skill
    import sapien
    env = make_env(task["env_id"], task["horizon"])
    states, flat, peg = [], [], []
    for seed in seeds:
        env.reset(seed=seed)
        u = env.unwrapped
        states.append(_np(u.get_state()).reshape(-1))
        flat.append(flat_state(u))
        peg.append(_np(u.peg.pose.raw_pose).reshape(-1))
    meta = {"setting": "maniskill_lift_peg_upright_act", "benchmark": "maniskill", "task": "lift_peg_upright",
            "env_id": task["env_id"], "split": "heldout", "n": len(seeds), "seeds": f"{seeds[0]:,}-{seeds[-1]:,}",
            "horizon": task["horizon"], "env_kwargs": {k: v for k, v in ENV_KWARGS.items()},
            "success": "env info['success'] at any of the 100 steps (success_once; terminations ignored)",
            "actions_per_chunk": 20, "reset": "env.reset(seed=seed)",
            "versions": {"mani_skill": importlib.metadata.version("mani_skill"),
                         "mani_skill.__version__": getattr(mani_skill, "__version__", "?"), "sapien": sapien.__version__,
                         "numpy": np.__version__},
            "arrays": {"states": "float32 [N, D]: env.unwrapped.get_state() after reset (restore with set_state)",
                       "flat_states": "float32 [N, 57]: actors then articulations, names sorted (ms3_to_demo layout)",
                       "peg_pose": "float32 [N, 7]: peg position + quaternion (wxyz)"}}
    p = S.save(out, seeds, meta, states=np.stack(states), flat_states=np.stack(flat), peg_pose=np.stack(peg))
    print(f"wrote {len(seeds)} scenes -> {p}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", default="lift_peg_upright")
    p.add_argument("--arch", default="act", choices=["act", "act_c"])
    p.add_argument("--ckpt", required=True)
    p.add_argument("--step", type=int, default=0, help="with a run folder: the checkpoint of this training step")
    p.add_argument("--split",  # heldout = the held-out evaluation scenes
                   default="dev")
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--record", type=int, default=0)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--n-action-steps", type=int, default=0)
    p.add_argument("--out", required=True)
    p.add_argument("--condition", default="")
    p.add_argument("--data", default="")
    p.add_argument("--scenes", default=None, help="held-out scene file to run")
    p.add_argument("--export-scenes", default=None, metavar="FILE", help="write the split's scenes to FILE and exit")
    a = p.parse_args()
    if a.task not in TASKS:
        raise SystemExit(f"unknown task {a.task} (have {sorted(TASKS)})")
    task = TASKS[a.task]
    if a.n_action_steps and not 1 <= a.n_action_steps <= task["nas_max"]:
        raise SystemExit(f"--n-action-steps must be 1..{task['nas_max']} (chunk {task['nas_max']})")
    if a.n_action_steps:
        os.environ["ACT_N_ACTION_STEPS"] = str(a.n_action_steps)   # read by policies/act/image_act_policy.Policy
    else:
        os.environ.pop("ACT_N_ACTION_STEPS", None)
    seeds = scenes(task, a.split, a.start, a.n) if not a.scenes else None
    if a.export_scenes:
        return export_scenes(task, seeds, a.export_scenes)
    refs = None
    if a.scenes:
        sys.path.insert(0, str(REPO))
        from benchmarks import scenes as S
        sc = S.load(a.scenes)
        idx = S.select(sc, a.start, a.n)
        seeds = [int(sc["seeds"][i]) for i in idx]
        refs = {int(sc["seeds"][i]): sc["states"][i] for i in idx}
    ckpt = resolve_ckpt(a.ckpt, a.step)
    out = Path(a.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    lowdim = a.split == "dev"          # every dev episode keeps its low-dimensional record; heldout keeps none
    rec = max(0, min(a.record, len(seeds))) if lowdim else 0
    cfg = {"ckpt": str(ckpt), "policy_python": os.environ.get("ACT_PYTHON", sys.executable),
           "env_id": task["env_id"], "horizon": task["horizon"], "rollouts": str(out.parent / "rollouts")}
    workers = max(1, min(a.workers, len(seeds)))
    t0 = time.time()
    rows = []
    with mp.get_context("spawn").Pool(workers, initializer=_init, initargs=(cfg,)) as pool:
        for r in pool.imap_unordered(_episode, [(s, lowdim, i < rec, None if refs is None else refs[s])
                                                for i, s in enumerate(seeds)], chunksize=1):
            rows.append(r)
            print(json.dumps(r), flush=True)
    for f in (out.parent / "rollouts").glob("tmp_shard_*.part"):   # complete shards appear atomically
        os.replace(f, f.with_name(f.name[4:].replace(".part", ".hdf5")))
    rows.sort(key=lambda r: r["seed"])
    k = sum(r["success"] for r in rows)
    res = {"benchmark": "maniskill", "task": a.task, "arch": "act", "ckpt": str(ckpt), "split": a.split,
           "n": len(rows), "successes": k, "success": k / len(rows),
           "successes_at_end": sum(r["success_at_end"] for r in rows),
           "success_at_end": sum(r["success_at_end"] for r in rows) / len(rows),
           "seeds": seeds if a.split == "dev" else [seeds[0], seeds[-1]], "per_episode": rows,
           "condition": a.condition, "data": a.data, "n_action_steps": a.n_action_steps or None,
           "horizon": task["horizon"], "env_id": task["env_id"], "sensor_shader": "default",
           "recorded": rec, "recorded_lowdim": len(rows) if lowdim else 0, "seconds": round(time.time() - t0),
           "scenes": a.scenes and str(Path(a.scenes).resolve()),
           "scene_mismatches": None if refs is None else sum(not r.get("scene_match", True) for r in rows)}
    out.write_text(json.dumps(res, indent=1))
    print(f"{a.split}: success {k}/{len(rows)} = {res['success']:.3f}, success_at_end {res['success_at_end']:.3f}",
          flush=True)


if __name__ == "__main__":
    main()
