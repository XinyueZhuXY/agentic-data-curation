#!/usr/bin/env python
"""Evaluate an official-ACT checkpoint on sim_insertion (ACT repo sim_env) over seeded scenes.

    eval.py --ckpt RUN_DIR|RUN_DIR/<name>.ckpt [--ckpt-name policy_best.ckpt] --split heldout --n 200 [--start 0]
            [--n-action-steps K] [--workers 4] [--record K] --out RESULT.json [--condition C] [--data ID]
            [--train-seed 101] [--task insertion] [--arch act_official]

--n-action-steps K (the actions-executed-per-chunk setting): temporal ensembling off, a new chunk every K steps and
its first K actions executed (the repo's non-ensembled mode is K = 100). Default: temporal ensembling (the paper's).

The rollout loop is the ACT repo's `eval_bc` (imitate_episodes.py @742c753) line for line: the same policy build
(make_policy with the README's ACT config), dataset_stats.pkl pre/post-processing, query every step with temporal
ensembling (exp weights k = 0.01) or every chunk without it, 500 steps (SIM_TASK_CONFIGS episode_len), success =
the highest reward of the episode equals env.task.max_reward (4). The only change: the scene. eval_bc draws 50
scenes from the global numpy stream after set_seed(1000); here scene i is `np.random.seed(seed_i)` followed by the
repo's own sample_insertion_pose(), seed_i = 2,000,000 + start + i (heldout) or 1,000,000 + start + i (dev)
(the same peg/socket poses gym-aloha's reset(seed=seed_i) draws).
Records (dev split only; the held-out split keeps nothing but the result): every episode's low-dimensional record, for
the failure analysis and videos, in <out dir>/rollouts/shard_<w>.hdf5 (ep_<seed>: states [time, qpos, qvel], actions,
attrs seed, success); --record K additionally saves the first K episodes as mp4 (top camera, <out stem>_videos/).
Each worker writes its shard under a temporary name and renames it when its episodes are done.
--scenes FILE runs the scenes of a held-out scene file (evaluation/heldout_scenes/aloha_insertion_act.npz): seed i is still drawn
as above, then the stored peg/socket pose is used (and compared with the drawn one, `scene_match`).
--export-scenes FILE writes that file for the split's scenes (no policy needed).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPLIT_BASE = {"heldout": 2_000_000, "dev": 1_000_000}
TASK = "sim_insertion_human"


def _act_argv(ckpt_dir: str) -> list[str]:
    # detr/main.py re-parses sys.argv when the model is built; give it the README command
    return ["imitate_episodes.py", "--task_name", TASK, "--ckpt_dir", ckpt_dir, "--policy_class", "ACT",
            "--kl_weight", "10", "--chunk_size", "100", "--hidden_dim", "512", "--batch_size", "8",
            "--dim_feedforward", "3200", "--num_epochs", "2000", "--lr", "1e-5", "--seed", "0"]


def worker(job: dict) -> list[dict]:
    import numpy as np
    import torch
    os.environ.setdefault("MUJOCO_GL", "egl")
    repo = job["act_repo"]
    sys.path.insert(0, repo)
    os.chdir(repo)
    sys.argv = _act_argv(job["ckpt_dir"])
    import pickle
    from einops import rearrange
    import sim_env
    from sim_env import make_sim_env
    from utils import sample_insertion_pose, set_seed
    from imitate_episodes import make_policy
    from constants import SIM_TASK_CONFIGS

    torch.set_num_threads(1)
    set_seed(1000)
    camera_names = SIM_TASK_CONFIGS[TASK]["camera_names"]
    policy_config = {"lr": 1e-5, "num_queries": 100, "kl_weight": 10, "hidden_dim": 512, "dim_feedforward": 3200,
                     "lr_backbone": 1e-5, "backbone": "resnet18", "enc_layers": 4, "dec_layers": 7, "nheads": 8,
                     "camera_names": camera_names}
    policy = make_policy("ACT", policy_config)
    print(policy.load_state_dict(torch.load(os.path.join(job["ckpt_dir"], job["ckpt"]), map_location="cuda")))
    policy.cuda()
    policy.eval()
    with open(os.path.join(job["ckpt_dir"], "dataset_stats.pkl"), "rb") as f:
        stats = pickle.load(f)
    pre_process = lambda s_qpos: (s_qpos - stats["qpos_mean"]) / stats["qpos_std"]  # noqa: E731
    post_process = lambda a: a * stats["action_std"] + stats["action_mean"]  # noqa: E731
    env = make_sim_env(TASK)
    env_max_reward = env.task.max_reward
    max_timesteps = SIM_TASK_CONFIGS[TASK]["episode_len"]
    state_dim = 14
    temporal_agg = job["temporal_agg"]
    num_queries = policy_config["num_queries"]
    query_frequency = 1 if temporal_agg else int(job.get("n_action_steps") or num_queries)

    def get_image(ts):
        curr = np.stack([rearrange(ts.observation["images"][c], "h w c -> c h w") for c in camera_names], axis=0)
        return torch.from_numpy(curr / 255.0).float().cuda().unsqueeze(0)

    lowdim = bool(job["rollout_dir"])   # dev: every episode's low-dim record; heldout: none
    if lowdim:
        shard = Path(job["rollout_dir"]) / f"shard_{job['shard']:02d}.hdf5"
        shard_tmp = shard.with_name(f".{shard.name}.tmp")   # renamed to shard when this worker's episodes are done
    out = []
    stored = job.get("stored")
    for seed, record in job["episodes"]:
        t0 = time.time()
        np.random.seed(seed)
        sim_env.BOX_POSE[0] = np.concatenate(sample_insertion_pose())
        match = None
        if stored is not None:   # --scenes: the stored peg + socket pose of this scene
            match = bool(np.allclose(sim_env.BOX_POSE[0], stored[seed], rtol=0, atol=1e-12))
            sim_env.BOX_POSE[0] = np.array(stored[seed])
        ts = env.reset()
        if temporal_agg:
            all_time_actions = torch.zeros([max_timesteps, max_timesteps + num_queries, state_dim]).cuda()
        rewards, frames, states, actions = [], [], [], []
        with torch.inference_mode():
            for t in range(max_timesteps):
                obs = ts.observation
                if record:
                    frames.append(obs["images"]["top"])
                if lowdim:
                    d = env.physics.data
                    states.append(np.concatenate([[d.time], d.qpos, d.qvel]))
                qpos = torch.from_numpy(pre_process(np.array(obs["qpos"]))).float().cuda().unsqueeze(0)
                curr_image = get_image(ts)
                if t % query_frequency == 0:
                    all_actions = policy(qpos, curr_image)
                if temporal_agg:
                    all_time_actions[[t], t:t + num_queries] = all_actions
                    a_t = all_time_actions[:, t]
                    a_t = a_t[torch.all(a_t != 0, axis=1)]
                    w = np.exp(-0.01 * np.arange(len(a_t)))
                    w = torch.from_numpy(w / w.sum()).cuda().unsqueeze(dim=1)
                    raw_action = (a_t * w).sum(dim=0, keepdim=True)
                else:
                    raw_action = all_actions[:, t % query_frequency]
                action = post_process(raw_action.squeeze(0).cpu().numpy())
                if lowdim:
                    actions.append(action)
                ts = env.step(action)
                rewards.append(ts.reward)
        rewards = np.array(rewards)
        highest = float(np.max(rewards[rewards != None]))  # noqa: E711 (the repo's filter)
        ok = highest == env_max_reward
        first = next((i + 1 for i, r in enumerate(rewards) if r == env_max_reward), None)
        if record:
            from visualize_episodes import save_videos
            vd = Path(job["video_dir"])
            vd.mkdir(parents=True, exist_ok=True)
            name = f"seed{seed}_{'ok' if ok else 'fail'}.mp4"
            save_videos([{"top": f} for f in frames], 0.02, video_path=str(vd / f".tmp_{name}"))
            os.replace(vd / f".tmp_{name}", vd / name)
        if lowdim:
            import h5py
            shard.parent.mkdir(parents=True, exist_ok=True)
            with h5py.File(shard_tmp, "a") as h5:
                if f"ep_{seed}" in h5:
                    del h5[f"ep_{seed}"]
                g = h5.create_group(f"ep_{seed}")
                g.create_dataset("states", data=np.asarray(states), compression="gzip", compression_opts=1)
                g.create_dataset("actions", data=np.asarray(actions, np.float32))
                g.create_dataset("step_index", data=np.zeros(len(actions), np.int32))
                g.attrs.update(seed=seed, success=bool(ok), steps=len(actions), model_file="bimanual_viperx_insertion.xml")
        row = {"seed": int(seed), "success": bool(ok), "highest_reward": highest,
               "episode_return": float(np.sum(rewards[rewards != None])),  # noqa: E711
               "first_success_step": first, "steps": int(max_timesteps), "wall_s": round(time.time() - t0, 1)}
        if match is not None:
            row["scene_match"] = match
        out.append(row)
        print(json.dumps(row), flush=True)
    if lowdim and shard_tmp.exists():
        os.replace(shard_tmp, shard)
    return out


def export_scenes(act_repo: str, seeds: list[int], out: str) -> None:
    """Peg and socket poses (sample_insertion_pose after np.random.seed(seed)) and the initial physics state
    [time, qpos, qvel] after env.reset() of every scene."""
    import numpy as np
    os.environ.setdefault("MUJOCO_GL", "egl")
    sys.path.insert(0, act_repo)
    cwd = os.getcwd()
    os.chdir(act_repo)
    import sim_env
    from sim_env import make_sim_env
    from utils import sample_insertion_pose
    from constants import SIM_TASK_CONFIGS
    env = make_sim_env(TASK)
    poses, states = [], []
    for seed in seeds:
        np.random.seed(seed)
        sim_env.BOX_POSE[0] = np.concatenate(sample_insertion_pose())
        poses.append(np.array(sim_env.BOX_POSE[0]))
        env.reset()
        d = env.physics.data
        states.append(np.concatenate([[d.time], d.qpos, d.qvel]))
    os.chdir(cwd)
    sys.path.insert(0, str(HERE.parents[1]))
    from benchmarks import scenes as S
    import mujoco
    meta = {"setting": "aloha_insertion_act", "benchmark": "aloha", "task": "insertion", "env": TASK,
            "split": "heldout", "n": len(seeds), "seeds": f"{seeds[0]:,}-{seeds[-1]:,}",
            "horizon": SIM_TASK_CONFIGS[TASK]["episode_len"], "control": "joint positions, 50 Hz",
            "success": "highest reward of the episode == env.task.max_reward (4: peg inserted in socket)",
            "actions_per_chunk": "temporal ensembling (query every step, exp weights k = 0.01)",
            "reset": "np.random.seed(seed); sim_env.BOX_POSE[0] = concat(utils.sample_insertion_pose()); env.reset()",
            "versions": {"act": "tonyzhaozh/act@742c753", "mujoco": mujoco.__version__, "numpy": np.__version__},
            "arrays": {"box_pose": "float64 [N, 14]: peg (x, y, z, qw, qx, qy, qz) then socket, the poses "
                                   "sim_env.BOX_POSE[0] is set to before env.reset()",
                       "states": "float64 [N, 1 + nq + nv]: physics time, qpos, qvel right after env.reset()"}}
    p = S.save(out, seeds, meta, box_pose=np.stack(poses), states=np.stack(states))
    print(f"wrote {len(seeds)} scenes -> {p}")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True, help="run dir (with --ckpt-name) or a .ckpt file in it")
    p.add_argument("--ckpt-name", default="policy_best.ckpt")
    p.add_argument("--task", default="insertion", choices=["insertion"])
    p.add_argument("--arch", default="act_official", choices=["act_official"])
    p.add_argument("--n-action-steps", type=int, default=0)
    p.add_argument("--split",  # heldout = the held-out evaluation scenes
                   default="dev", choices=sorted(SPLIT_BASE))
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--no-temporal-agg", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--record", type=int, default=0)
    p.add_argument("--act-repo", default=os.environ.get("ALOHA_ACT_ROOT"))
    p.add_argument("--out", required=True)
    p.add_argument("--condition", default="")
    p.add_argument("--data", default="")
    p.add_argument("--train-seed", type=int, default=None)
    p.add_argument("--scenes", default=None, help="held-out scene file (evaluation/heldout_scenes/aloha_insertion_act.npz)")
    p.add_argument("--export-scenes", default=None, metavar="FILE", help="write the split's scenes to FILE and exit")
    a = p.parse_args(argv)
    if a.export_scenes:
        base = SPLIT_BASE[a.split] + a.start
        return export_scenes(os.path.abspath(a.act_repo), [base + i for i in range(a.n)], a.export_scenes)
    ck = Path(a.ckpt)
    if ck.is_file():
        a.ckpt_dir, a.ckpt = str(ck.parent), ck.name
    else:
        a.ckpt_dir, a.ckpt = str(ck), a.ckpt_name
    if a.n_action_steps and not 1 <= a.n_action_steps <= 100:
        raise SystemExit("--n-action-steps must be 1..100 (the chunk is 100)")
    temporal = not a.no_temporal_agg and not a.n_action_steps
    import multiprocessing as mp
    base = SPLIT_BASE[a.split] + a.start
    dev = a.split != "heldout"             # the held-out split keeps no records (success only)
    episodes = [(base + i, dev and i < a.record) for i in range(a.n)]
    stored = None
    if a.scenes:
        sys.path.insert(0, str(HERE.parents[1]))
        from benchmarks import scenes as S
        sc = S.load(a.scenes)
        idx = S.select(sc, a.start, a.n)
        episodes = [(int(sc["seeds"][j]), dev and i < a.record) for i, j in enumerate(idx)]
        stored = {int(sc["seeds"][j]): sc["box_pose"][j] for j in idx}
    W = max(1, min(a.workers, len(episodes)))
    out = Path(a.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    jobs = [{"act_repo": os.path.abspath(a.act_repo), "ckpt_dir": os.path.abspath(a.ckpt_dir), "ckpt": a.ckpt,
             "temporal_agg": temporal, "n_action_steps": a.n_action_steps, "episodes": episodes[w::W], "shard": w,
             "video_dir": str(out.with_suffix("")) + "_videos", "rollout_dir": str(out.parent / "rollouts") if dev else "",
             "stored": None if stored is None else {sd: stored[sd] for sd, _ in episodes[w::W]}}
            for w in range(W)]
    t0 = time.time()
    with mp.get_context("spawn").Pool(W) as pool:
        rows = sorted((r for part in pool.map(worker, jobs) for r in part), key=lambda r: r["seed"])
    n_ok = sum(r["success"] for r in rows)
    res = {"benchmark": "aloha_act", "task": "insertion", "arch": "act_official", "ckpt": str(Path(a.ckpt_dir) / a.ckpt),
           "split": a.split, "n": len(rows), "success": round(n_ok / max(len(rows), 1), 4), "successes": n_ok,
           "seeds": [r["seed"] for r in rows], "per_episode": rows, "condition": a.condition, "data": a.data,
           "train_seed": a.train_seed, "temporal_agg": temporal, "n_action_steps": a.n_action_steps or None,
           "version": "aloha-act-v1", "scenes": a.scenes and os.path.abspath(a.scenes),
           "protocol": f"ACT eval_bc loop, scene np.random.seed({base}+i) + sample_insertion_pose(), 500 steps, "
                       "success = max reward 4", "date": time.strftime("%Y-%m-%d"), "wall_s": round(time.time() - t0)}
    for r in range(5):
        res[f"reward_ge_{r}"] = sum(e["highest_reward"] >= r for e in rows)
    out.write_text(json.dumps(res, indent=1))
    print(f"insertion act_official {a.split} {a.ckpt}: {n_ok}/{len(rows)} = {res['success']:.3f} -> {out}")


if __name__ == "__main__":
    main()
