#!/usr/bin/env python
"""Evaluate a SmolVLA (LeRobot) checkpoint on LIBERO-10.

    python -m benchmarks.libero.eval --task libero_10[/K] --arch smolvla --ckpt RUN_DIR|CHECKPOINT_DIR
        --split dev|heldout|official --n N [--start 0] [--workers W] [--device cuda] [--n-action-steps K]
        [--record R] --out RESULT.json

Splits (10 settle steps, then at most 520 policy steps; success = LIBERO's goal predicates):
  heldout   500 held-out generated scenes: episode i -> task t = i // 50, scene j = i % 50, LIBERO placement sampler
            seeded with 7,300,000 + 50 t + j (no init state). Two scenes that fail an outcome-blind validity check
            (an object off its support or out of reach after settling) are replaced by spare seeds of the same task.
  dev       episode i -> task i % 10, sampler seed 1,000,000 + i (three invalid scenes replaced the same way).
  official  LIBERO's 500 official init states: episode i -> task i // 50, init state i % 50 (recorded seed
            2,000,000 + i).
--task libero_10/K restricts to task K (heldout / official: its 50 scenes). A policy whose state has 8 + 10 dims gets
the task one-hot appended (policies/to_lerobot.py --task-onehot).
--ckpt: a LeRobot pretrained_model folder, a checkpoint folder (train/checkpoints/<step>), or a run folder (last).
--n-action-steps K: actions executed per predicted chunk (0 = the checkpoint's value).
Dev split: EVERY episode keeps its low-dimensional record for the failure analysis in <out dir>/rollouts/shard_<w>.hdf5,
group ep_<S>: states (flattened MuJoCo sim state before each policy step), actions, step_index, attrs seed, task_id,
init_state, success, steps, language, model_file (written as shard_<w>.hdf5.part, renamed when the worker ends).
--record R: the first R episodes also keep frames / wrist_frames in that group and
<out stem>_videos/seed<S>_t<task>_{ok,fail}.mp4. Held-out / official splits: no records at all (success only).
--scenes FILE: run the scenes of a held-out scene file (evaluation/heldout_scenes/libero_long_smolvla.npz): episode i is reset
with the file's seed and task, then set to the file's initial state (LIBERO set_init_state, as for official init
states) before the settle steps; `scene_match` says whether the seeded reset already gave that state.
--export-scenes FILE: write that file for the split's scenes (no policy needed).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

# held-out / dev scenes that fail the validity check -> the next valid spare seed of the same task
HELDOUT_REPLACE = {7_300_080: 7_301_100,   # task 1 scene 30: cream cheese box on the floor
                7_300_094: 7_301_101}   # task 1 scene 44: cream cheese box beyond the arm's reach
DEV_REPLACE = {1_000_171: 1_003_000, 1_000_291: 1_003_001, 1_000_541: 1_003_002}   # task 1: box on the floor


def episodes_for(split: str, n: int, start: int, only_task: int | None) -> list[tuple[int, int, int | None]]:
    eps = []
    for i in range(start, start + n):
        if split == "official":
            task, init = (i // 50, i % 50) if only_task is None else (only_task, i % 50)
            eps.append((2_000_000 + (task * 50 + init if only_task is not None else i), task, init))
        elif split == "heldout":
            task, j = (i // 50, i % 50) if only_task is None else (only_task, i % 50)
            seed = 7_300_000 + 50 * task + j
            eps.append((HELDOUT_REPLACE.get(seed, seed), task, None))
        else:
            eps.append((DEV_REPLACE.get(1_000_000 + i, 1_000_000 + i), i % 10 if only_task is None else only_task, None))
    return eps


def worker(job: dict) -> list[dict]:
    import torch
    torch.set_num_threads(1)  # one CPU thread per rollout worker
    sys.path.insert(0, str(REPO))
    from benchmarks.libero.env import make_env
    from policies.lerobot.policy import LeRobotPolicy
    from policies.lerobot.rollout import save_video

    policy = LeRobotPolicy(job["ckpt"], device=job["device"],
                            overrides={"n_action_steps": job["n_action_steps"]} if job.get("n_action_steps") else None)
    onehot = policy.state_dim == 18
    out, env = [], None
    lowdim = job.get("lowdim", False)   # dev: every episode's states/actions; record: + frames and video
    shard = Path(job["rollout_dir"]) / f"shard_{job['shard']:02d}.hdf5"
    part = shard.with_name(shard.name + ".part")
    part.unlink(missing_ok=True)      # a crashed earlier attempt's partial shard
    stored = job.get("stored") or {}
    from benchmarks import scenes as S
    for (seed, task, init), record in job["episodes"]:
        keep = record or lowdim
        if env is not None:   # a newly built env for every episode (LIBERO re-randomizes fixtures when reused)
            env.close()
        env = make_env(task, obs="image")
        t0 = time.time()
        ref = stored.get(seed)
        obs = env.reset(seed, init_state=init if ref is None else ref)
        match = None if ref is None else bool(
            env.reset_state.shape == ref.shape and np.allclose(env.reset_state, ref, rtol=0, atol=1e-9)
            and S.sha256_text(env.model_xml()) == job["xml_sha"][seed])
        policy.reset()
        frames = [obs["images"]["image"]] if record else None
        wrist, states, actions = [], [], []
        steps = 0
        for steps in range(1, env.max_steps + 1):
            state = obs["state"]
            if onehot:
                state = np.concatenate([state, np.eye(10, dtype=np.float32)[task]])
            if keep:
                states.append(env.get_state())
            if record:
                wrist.append(obs["images"]["image2"])
            action = policy.act(obs["images"], state, env.language)
            if keep:
                actions.append(np.asarray(action, np.float32))
            obs, done, _ = env.step(action)
            if record:
                frames.append(obs["images"]["image"])
            if done:
                break
        ok = env.success()
        if record:
            save_video(frames, Path(job["video_dir"]) / f"seed{seed}_t{task}_{'ok' if ok else 'fail'}.mp4", fps=env.fps)
        if keep:
            import h5py
            part.parent.mkdir(parents=True, exist_ok=True)
            with h5py.File(part, "a") as h5:
                if f"ep_{seed}" in h5:
                    del h5[f"ep_{seed}"]
                g = h5.create_group(f"ep_{seed}")
                T = len(actions)
                g.create_dataset("states", data=np.asarray(states), compression="gzip", compression_opts=1)
                g.create_dataset("actions", data=np.asarray(actions))
                g.create_dataset("step_index", data=np.zeros(T, np.int32))
                if record:
                    g.create_dataset("frames", data=np.asarray(frames[:T]), chunks=(1, *frames[0].shape), compression="lzf")
                    g.create_dataset("wrist_frames", data=np.asarray(wrist), chunks=(1, *wrist[0].shape), compression="lzf")
                g.attrs.update(seed=seed, task_id=task, init_state=-1 if init is None else int(init), success=bool(ok),
                               steps=T, language=env.language, model_file=env.model_xml())
        row = {"seed": seed, "task_id": task, "init_state": init, "success": bool(ok), "steps": steps,
               "wall_s": round(time.time() - t0, 1)}
        if match is not None:
            row["scene_match"] = match
        out.append(row)
        print(f"seed {seed} task {task} init {init} {'OK' if ok else 'fail'} steps {steps}", flush=True)
    if part.exists():
        import os
        os.replace(part, shard)
    return out


def export_scenes(eps, out: str) -> None:
    """Initial simulator state of every scene: env.get_sim_state() right after the seeded reset (before the settle
    steps; the form of LIBERO's own init files), the state after the 10 settle steps, the object poses after settling
    and the model XML hash."""
    sys.path.insert(0, str(REPO))
    from benchmarks import scenes as S
    from benchmarks.libero.env import MAX_STEPS, NUM_WAIT, make_env
    init, settled, xml_sha, xmls, tasks, objs, lang = [], [], [], [], [], [], {}
    for seed, task, _ in eps:
        env = make_env(task, obs="image")
        env.reset(seed)
        init.append(env.reset_state)
        settled.append(env.get_state())
        xmls.append(env.model_xml())
        xml_sha.append(S.sha256_text(xmls[-1]))
        objs.append(json.dumps({k: np.asarray(v).round(6).tolist() for k, v in env.privileged().items()}))
        tasks.append(task)
        lang[task] = env.language
        env.close()
    D = max(len(x) for x in init)   # tasks have different objects: pad with NaN, true length in state_len
    pad = lambda xs: np.stack([np.concatenate([x, np.full(D - len(x), np.nan)]) for x in xs])  # noqa: E731
    import robosuite
    meta = {"setting": "libero_long_smolvla", "benchmark": "libero", "task": "libero_10", "split": "heldout",
            "n": len(eps), "seeds": "7,300,000 + 50 task + j, j < 50; task 1 j = 30, 44 replaced by 7,301,100 and "
            "7,301,101 (outcome-blind validity check: an object off its support or out of reach after settling)",
            "horizon": MAX_STEPS, "settle_steps": NUM_WAIT,
            "success": "LIBERO's goal predicates (env.check_success() or done) at any step",
            "actions_per_chunk": {"benchmark_data": 1, "initial_code": 1, "final_code": 25},
            "languages": {str(k): v for k, v in sorted(lang.items())},
            "versions": {"robosuite": robosuite.__version__, "numpy": np.__version__},
            "arrays": {"task_id": "int [N]: LIBERO-10 task index",
                       "init_states": "float64 [N, D]: env.get_sim_state() after the seeded reset, before settling "
                                      "(restore with set_init_state, then the settle steps); NaN-padded to the "
                                      "longest task, true length in state_len",
                       "state_len": "int [N]: length of each scene's state vector",
                       "settled_states": "float64 [N, D]: the state after the settle steps (what the policy sees first)",
                       "model_xml_sha256": "sha256 of the episode's MuJoCo model XML",
                       "model_xml": "str [N]: the episode's MuJoCo model XML (the states are only valid on it)",
                       "object_poses": "JSON per scene: object body pos + quat (wxyz) after settling"}}
    p = S.save(out, [e[0] for e in eps], meta, task_id=np.array(tasks), init_states=pad(init),
               settled_states=pad(settled), state_len=np.array([len(x) for x in init]), model_xml_sha256=np.array(xml_sha), model_xml=np.array(xmls), object_poses=np.array(objs))
    print(f"wrote {len(eps)} scenes -> {p}")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", default="libero_10")
    p.add_argument("--arch", default="smolvla", choices=["smolvla"])
    p.add_argument("--ckpt", required=True)
    p.add_argument("--split",  # heldout = the held-out evaluation scenes
                   default="dev", choices=["dev", "heldout", "official"])
    p.add_argument("--n", type=int, default=500)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--record", type=int, default=0)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", required=True)
    p.add_argument("--n-action-steps", type=int, default=0,
                   help="actions executed per predicted chunk (0 = the checkpoint's value)")
    p.add_argument("--condition", default="")
    p.add_argument("--data", default="")
    p.add_argument("--scenes", default=None, help="held-out scene file to run")
    p.add_argument("--export-scenes", default=None, metavar="FILE", help="write the split's scenes to FILE and exit")
    args = p.parse_args(argv)

    sys.path.insert(0, str(REPO))
    from benchmarks.libero.env import MAX_STEPS
    from policies.lerobot.policy import resolve_checkpoint
    from policies.lerobot.rollout import run_pool, write_result

    only = int(args.task.split("/")[1]) if "/" in args.task else None
    eps = episodes_for(args.split, args.n, args.start, only)
    dev = args.split == "dev"   # held-out / official: success only, nothing recorded
    if args.export_scenes:
        return export_scenes(eps, args.export_scenes)
    stored = None
    if args.scenes:
        from benchmarks import scenes as S
        sc = S.load(args.scenes)
        idx = [i for i in S.select(sc, 0, None) if only is None or int(sc["task_id"][i]) == only]
        idx = idx[args.start:args.start + args.n]
        eps = [(int(sc["seeds"][i]), int(sc["task_id"][i]), None) for i in idx]
        stored = {int(sc["seeds"][i]): sc["init_states"][i][:int(sc["state_len"][i])] for i in idx}
        xml_sha = {int(sc["seeds"][i]): str(sc["model_xml_sha256"][i]) for i in idx}
    eps = [(e, dev and i < args.record) for i, e in enumerate(eps)]
    # contiguous blocks keep each worker on few tasks
    k = max(1, min(args.workers, len(eps)))
    blocks = [eps[i * len(eps) // k:(i + 1) * len(eps) // k] for i in range(k)]
    ckpt = resolve_checkpoint(args.ckpt)
    video_dir = str(Path(args.out).with_suffix("")) + "_videos"
    rollout_dir = str(Path(args.out).resolve().parent / "rollouts")
    jobs = [{"ckpt": str(ckpt), "device": args.device, "episodes": b, "video_dir": video_dir,
             "rollout_dir": rollout_dir, "shard": i, "lowdim": dev, "n_action_steps": args.n_action_steps,
             "stored": None if stored is None else {e[0][0]: stored[e[0][0]] for e in b},
             "xml_sha": None if stored is None else {e[0][0]: xml_sha[e[0][0]] for e in b}}
            for i, b in enumerate(blk for blk in blocks if blk)]
    t0 = time.time()
    per_episode = run_pool(worker, jobs, len(jobs))
    per_task = {}
    for e in per_episode:
        per_task.setdefault(e["task_id"], []).append(e["success"])
    protocol = {"official": "official init states, 50/task",
                "heldout": "held-out generated scenes 7,300,000 + 50*task + j (2 replaced), 50/task",
                "dev": "sampled scenes 1,000,000 + i"}[args.split]
    res = write_result(args.out, benchmark="libero", task=args.task, arch=args.arch, ckpt=str(ckpt),
                       split_name=args.split, per_episode=per_episode, condition=args.condition, data=args.data,
                       extra={"wall_s": round(time.time() - t0), "n_action_steps": args.n_action_steps or None,
                              "scenes": args.scenes and str(Path(args.scenes).resolve()),
                              "scene_mismatches": None if stored is None else
                              sum(not e.get("scene_match", True) for e in per_episode),
                              "per_task": {str(t): round(float(np.mean(v)), 4) for t, v in sorted(per_task.items())},
                              "protocol": f"{protocol}, {MAX_STEPS} steps"})
    print(f"{args.task} {args.arch} {args.split}: {res['successes']}/{res['n']} = {res['success']:.3f} -> {args.out}")


if __name__ == "__main__":
    main()
