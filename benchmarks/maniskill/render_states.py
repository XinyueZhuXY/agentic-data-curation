"""Re-render a ManiSkill trajectory file from its recorded env states (no physics replay) -> replay_trajectory layout.

    python -I render_states.py SRC.h5 OUT.h5 [--num-procs 10] [--max-episode-steps 100] [--count N]

Every step's frame and robot state are rendered from the recorded state itself: for each episode,
env.reset(seed=episode_seed) (same scene build), then for t = 0..T: set_state_dict(states[t]) and get_obs(). Actions
are copied unchanged. The env is the policy's (obs rgb, pd_ee_delta_pose, sensor + human-render shader "default", CPU
sim), so frames come from the renderer the evaluation uses. Used for the privileged-code demos and for ManiSkill's
released LiftPegUpright demos (RL rollouts in the GPU simulator, which an open-loop CPU action replay does not
reproduce).

Output = the layout replay_trajectory --save-traj writes (what ms3_to_demo.py reads): traj_<i>/actions [T,7],
obs/agent/{qpos,qvel} [T+1], obs/extra/tcp_pose [T+1], obs/sensor_data/<cam>/rgb [T+1,H,W,3], env_states/... [T+1]
(copied from the source), success [T] (env.evaluate() at each re-rendered state t+1), plus OUT.json with the source
episodes (episode_seed, elapsed_steps) and env_info. Episode ids kept from the source.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np

ENV_KWARGS = dict(obs_mode="rgb", control_mode="pd_ee_delta_pose", render_mode="rgb_array", reward_mode="sparse",
                  sensor_configs=dict(shader_pack="default"), human_render_camera_configs=dict(shader_pack="default"),
                  sim_backend="cpu", reconfiguration_freq=1)


def _np(x):
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


def _tree(g):
    import h5py
    return {k: (_tree(v) if isinstance(v, h5py.Group) else v[()]) for k, v in g.items()}


def _index(tree, t):
    return {k: (_index(v, t) if isinstance(v, dict) else v[t]) for k, v in tree.items()}


def _worker(payload):
    src, out, env_id, max_steps, eps = payload
    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    import gymnasium as gym
    import h5py
    import mani_skill.envs  # noqa: F401
    env = gym.make(env_id, max_episode_steps=max_steps, **ENV_KWARGS)
    u = env.unwrapped
    done = []
    with h5py.File(src, "r") as f, h5py.File(out, "w") as g:
        for e in eps:
            t_src = f[f"traj_{e['episode_id']}"]
            states = _tree(t_src["env_states"])
            acts = t_src["actions"][()]
            T = len(acts)
            env.reset(seed=int(e["episode_seed"]))
            frames = {}
            qpos, qvel, tcp, succ = [], [], [], []
            for t in range(T + 1):
                u.set_state_dict({k: (_index(v, t) if isinstance(v, dict) else v[t]) for k, v in states.items()})
                obs = u.get_obs()
                for c, d in obs["sensor_data"].items():
                    frames.setdefault(c, []).append(_np(d["rgb"])[0].astype(np.uint8))
                qpos.append(_np(obs["agent"]["qpos"])[0]); qvel.append(_np(obs["agent"]["qvel"])[0])
                tcp.append(_np(obs["extra"]["tcp_pose"])[0])
                if t > 0:
                    succ.append(bool(_np(u.evaluate()["success"]).reshape(-1)[0]))
            d = g.create_group(f"traj_{e['episode_id']}")
            d.create_dataset("actions", data=acts)
            d.create_dataset("success", data=np.array(succ))
            o = d.create_group("obs")
            o.create_dataset("agent/qpos", data=np.stack(qpos)); o.create_dataset("agent/qvel", data=np.stack(qvel))
            o.create_dataset("extra/tcp_pose", data=np.stack(tcp))
            for c, fr in frames.items():
                o.create_dataset(f"sensor_data/{c}/rgb", data=np.stack(fr), compression="lzf")
            t_src.copy("env_states", d)
            done.append(dict(e, success=bool(succ[-1]), success_any=bool(any(succ)),
                             reset_kwargs={"options": {}, "seed": int(e["episode_seed"])}))
    env.close()
    return done


def main():
    p = argparse.ArgumentParser()
    p.add_argument("src"); p.add_argument("out")
    p.add_argument("--num-procs", type=int, default=10)
    p.add_argument("--max-episode-steps", type=int, default=100)
    p.add_argument("--count", type=int, default=0)
    a = p.parse_args()
    src, out = Path(a.src).resolve(), Path(a.out).resolve()
    meta = json.loads(src.with_suffix(".json").read_text())
    env_id = meta["env_info"]["env_id"]
    eps = sorted(meta["episodes"], key=lambda e: e["episode_id"])
    if a.count:
        eps = eps[: a.count]
    chunks = [eps[i::a.num_procs] for i in range(a.num_procs)]
    parts = [out.with_name(f"{out.stem}.part{i}.h5") for i in range(a.num_procs)]
    with mp.get_context("spawn").Pool(a.num_procs) as pool:
        res = pool.map(_worker, [(str(src), str(parts[i]), env_id, a.max_episode_steps, c) for i, c in enumerate(chunks)])
    import h5py
    with h5py.File(out, "w") as g:
        for part in parts:
            with h5py.File(part, "r") as f:
                for k in f:
                    f.copy(k, g)
            part.unlink()
    episodes = sorted([e for r in res for e in r], key=lambda e: e["episode_id"])
    out.with_suffix(".json").write_text(json.dumps({
        "env_info": {"env_id": env_id, "env_kwargs": ENV_KWARGS, "max_episode_steps": a.max_episode_steps},
        "source": src.name, "method": "render_states.py (set_state_dict per recorded state, get_obs)",
        "episodes": episodes}, indent=1))
    print(f"wrote {out}: {len(episodes)} episodes, success at last state {sum(e['success'] for e in episodes)}, "
          f"any {sum(e['success_any'] for e in episodes)}")


if __name__ == "__main__":
    main()
