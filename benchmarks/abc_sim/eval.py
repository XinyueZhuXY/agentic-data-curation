#!/usr/bin/env python
"""Evaluate an ABC-DiT (or ABC-VLA) checkpoint on ABC-Sim over seeded or stored scenes.

    python -m benchmarks.abc_sim.eval --task load_plates_into_dish_rack --arch abc_dit --ckpt CKPT.pt
        --split heldout|dev --n 200 [--start 0] [--n-action-steps 15] [--workers 2] [--record 0]
        [--scenes FILE] [--export-scenes FILE] --out RESULT.json

Determinism & reproducibility:
- Runs CPU MuJoCo physics + EGL camera rendering (``camera_backend="mujoco"``) — never MJWarp — so
  rollouts are deterministic and reproducible across machines.
- Calls ``env.forget_arm_state()`` before every scene reset.
- Matches ``abc_minimal/eval_policy.py``'s official rollout loop (RTC with ``rtc_prefix_length=4`` capped
  to the checkpoint's trained ``max_action_prefix - 1``, ``execute_chunk_dim=15`` by default, overridable
  via ``--n-action-steps``, ``num_chunks=236`` = 3540 steps).
- On ``dev`` split: saves low-dimensional rollouts to ``<out dir>/rollouts/shard_<w>.hdf5`` (for failure
  analysis and visibility reports) and optional MP4 videos for the first ``--record K`` episodes.
- On ``heldout`` split: saves NO recordings (success metrics only).
- ``--export-scenes FILE`` resets the split's N scenes without a policy and saves ``seeds`` +
  ``randomizations`` JSON strings into ``FILE`` via ``benchmarks.scenes.save()``.
- ``--scenes FILE`` replays the exact stored ``RandomizationState`` for each scene.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmarks import scenes as scene_io  # noqa: E402
from benchmarks.abc_sim.common import (  # noqa: E402
    CHUNK_LENGTH,
    DEFAULT_EXECUTE_CHUNK_DIM,
    DEFAULT_NUM_CHUNKS,
    DEFAULT_RTC_PREFIX,
    RENDER_HW,
    SPLIT_BASE,
    configure_mujoco_gl,
    ensure_abc_repo,
    resolve_task,
    split_seeds,
    visible_gpu_ids,
)


CONTROL_STEPS = DEFAULT_EXECUTE_CHUNK_DIM * DEFAULT_NUM_CHUNKS


def evaluation_prompt(task: str, ckpt: Path) -> str:
    meta = resolve_task(task)
    if ckpt.name == "abc_dit_xl_200k_model.pt":
        # Upstream's sim_prompt_map differs from prompts derived from sim_task dataset names.
        sidecar = ckpt.with_suffix(".json")
        if sidecar.is_file():
            return json.loads(sidecar.read_text())["sim_prompt_map"][meta["abc_task"]]
        if meta["abc_task"] == "load_plates_into_dish_rack":
            return "sim load plates into tabletop dish rack"
        raise ValueError("parent checkpoint needs its prompt sidecar or an explicit --prompt")
    return meta["prompt"]


def chunk_budget(k: int, prefix: int, override: int | None) -> int:
    if prefix < 0 or not max(1, prefix) <= k <= CHUNK_LENGTH - prefix:
        raise ValueError(f"invalid chunk execution length {k} for prefix {prefix}")
    if override is not None and override < 1:
        raise ValueError("--num-chunks must be positive")
    return override or (CONTROL_STEPS + k - 1) // k


def _export_scenes(task: str, split: str, start: int, n: int, out_file: Path) -> int:
    """Reset N seeded scenes in CPU MuJoCo and write a held-out scene .npz file."""
    if out_file.suffix != ".npz" or out_file.exists():
        raise SystemExit("scene export requires a new .npz file")
    configure_mujoco_gl()
    ensure_abc_repo()
    import abc_sim
    import mujoco
    from abc_sim.randomization.core import RandomizationSamplingError

    meta_task = resolve_task(task)
    env = abc_sim.make_env(
        task=meta_task["abc_task"],
        prompt=meta_task["prompt"],
        render_cameras=False,
        camera_backend="mujoco",
        camera_height=RENDER_HW[0],
        camera_width=RENDER_HW[1],
    )
    raw_seeds = split_seeds(split, start, n)
    saved_seeds: list[int] = []
    saved_rands: list[str] = []
    try:
        reserved = set(raw_seeds)
        for s in raw_seeds:
            cur = s
            while True:
                env.forget_arm_state()
                try:
                    _, info = env.reset(seed=cur, randomize=True)
                    break
                except RandomizationSamplingError:
                    cur += 100_000
                    if cur >= SPLIT_BASE[split] + 1_000_000 or cur in reserved:
                        raise RuntimeError(f"no unused in-split replacement for seed {s}")
                    reserved.add(cur)
            r = info.get("randomization")
            rdict = r.to_dict() if hasattr(r, "to_dict") else (r if isinstance(r, dict) else {})
            if not rdict:
                raise RuntimeError(f"missing randomization for seed {cur}")
            saved_seeds.append(int(cur))
            saved_rands.append(json.dumps(rdict, sort_keys=True))
    finally:
        env.close()

    meta = {
        "benchmark": "abc_sim",
        "task": meta_task["abc_task"],
        "prompt": meta_task["prompt"],
        "split": split,
        "seed_start": int(raw_seeds[0]) if raw_seeds else 0,
        "num_scenes": len(saved_seeds),
        "mujoco_version": mujoco.__version__,
        "camera_backend": "mujoco",
        "camera_hw": list(RENDER_HW),
        "num_chunks": DEFAULT_NUM_CHUNKS,
        "execute_chunk_dim": DEFAULT_EXECUTE_CHUNK_DIM,
        "arrays": {"seeds": "int64 [N]", "randomizations": "str [N] JSON-serialized RandomizationState"},
    }
    scene_io.save(out_file, saved_seeds, meta, randomizations=np.array(saved_rands, dtype=str))
    print(f"exported {len(saved_seeds)} scenes -> {out_file}", flush=True)
    return 0


def _load_stored_scenes(path: Path, start: int, n: int | None, *, task: str, split: str):
    data = scene_io.load(path)
    for key, value in (("benchmark", "abc_sim"), ("task", task), ("split", split)):
        if data["meta"].get(key) != value:
            raise ValueError(f"{path}: expected scene {key} {value!r}")
    all_seeds = data["seeds"]
    if len(set(all_seeds)) != len(all_seeds) or len(data.get("randomizations", [])) != len(all_seeds):
        raise ValueError(f"{path}: expected one randomization per unique seed")
    if not all(SPLIT_BASE[split] <= s < SPLIT_BASE[split] + 1_000_000 for s in all_seeds):
        raise ValueError(f"{path}: seeds outside {split} split")
    idx = scene_io.select(data, start, n)
    if not idx:
        raise ValueError("empty scene selection")
    seeds = [int(data["seeds"][i]) for i in idx]
    rands = {s: json.loads(str(data["randomizations"][i])) for s, i in zip(seeds, idx)}
    for s, rand in rands.items():
        if not isinstance(rand, dict) or rand.get("seed") != s:
            raise ValueError(f"{path}: invalid randomization for seed {s}")
    return seeds, rands


def _sweep_step(sim, action: np.ndarray) -> dict[str, Any]:
    """SimTaskEnv.step_one discards the evaluation ABC already computed for this step."""
    *_, info = sim.env.step(np.asarray(action, dtype=np.float32), render_obs=False)
    return info["task_eval"]


def _standard_step(sim, action: np.ndarray) -> dict[str, Any]:
    sim.step_one(action)
    return sim.evaluate()


def _iter_episodes(job: dict[str, Any]):
    """Yield (seed, record_video) from a shared work-stealing queue or static shard."""
    queue = job.get("queue")
    if queue is None:
        yield from job["episodes"]
        return
    while (item := queue.get()) is not None:
        yield item


def _rollout_worker(job: dict[str, Any]) -> list[dict[str, Any]]:
    gpu_id = job.get("gpu_id")
    if gpu_id is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    configure_mujoco_gl(gpu_id)
    ensure_abc_repo()
    from concurrent.futures import ThreadPoolExecutor

    import h5py
    import torch

    from abc_minimal.config import SimEvalConfig
    from abc_minimal.eval_policy import RTCManager, resolve_prefix_length, rollout_over, video_frame
    from abc_minimal.policy import DiTInferencePolicy, VLAInferencePolicy
    from abc_minimal.sim_env import SimTaskEnv
    from abc_sim.randomization.core import RandomizationSamplingError
    from deploy.policy.selector import sniff_policy_kind
    from sim_adapters.sims.abc_sim.env import _save_model_xml

    torch.set_float32_matmul_precision("high")
    torch.set_num_threads(2)
    if torch.cuda.is_available():
        major, _minor = torch.cuda.get_device_capability(0)
        if major >= 10 and hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
            torch.backends.cuda.enable_cudnn_sdp(False)

    ckpt_path = Path(job["ckpt"]).expanduser().resolve()
    policy_kind = sniff_policy_kind(str(ckpt_path)) if job["policy_kind"] == "auto" else job["policy_kind"]
    exec_dim = int(job["execute_chunk_dim"])
    num_chunks = int(job["num_chunks"])
    use_rtc = bool(job["rtc"])
    rtc_prefix = int(job["rtc_prefix_length"])
    batch_worlds = max(1, int(job.get("batch_worlds", 1)))
    # Sweep's only evaluator history is a sticky success flag. Other tasks may
    # count calls (e.g. time spent upright), so retain their original schedule.
    advance = _sweep_step if job["abc_task"] == resolve_task("sweep")["abc_task"] else _standard_step

    cfg = SimEvalConfig(
        checkpoint=str(ckpt_path),
        policy=policy_kind,
        task=job["abc_task"],
        prompt=job["prompt"],
        num_chunks=num_chunks,
        execute_chunk_dim=exec_dim,
        camera_height=RENDER_HW[0],
        camera_width=RENDER_HW[1],
        camera_backend="mujoco",
        device=job["device"],
        fast_inference=bool(job["fast_inference"]),
        rtc=use_rtc,
        rtc_prefix_length=rtc_prefix,
        rtc_inference_lead_steps=rtc_prefix,
    )
    model_cfg = cfg.vla_model if policy_kind == "vla" else cfg.model
    device = "cuda" if (cfg.device == "auto" and torch.cuda.is_available()) else ("cpu" if cfg.device == "auto" else cfg.device)
    policy_cls = VLAInferencePolicy if policy_kind == "vla" else DiTInferencePolicy
    policy = policy_cls(ckpt_path, cfg, device, model_config=model_cfg)
    prefix_length = resolve_prefix_length(cfg, policy.trained_max_prefix, model_cfg)
    if cfg.rtc and cfg.rtc_prefix_length < 1:
        cfg.rtc = False
        use_rtc = False

    lowdim = bool(job["rollout_dir"])
    shard_h5 = None
    if lowdim:
        shard_path = Path(job["rollout_dir"]) / f"shard_{job['shard']:02d}.hdf5"
        shard_tmp = shard_path.with_name(f".{shard_path.name}.tmp")
        shard_path.parent.mkdir(parents=True, exist_ok=True)
        shard_h5 = h5py.File(shard_tmp, "w")

    rows_jsonl = Path(job["out_dir"]) / f"rows_{job['shard']:02d}.jsonl"
    video_dir = Path(job["video_dir"]) if job.get("video_dir") else None
    stored: dict[int, dict[str, Any]] = job.get("stored") or {}
    action_shape = (model_cfg.chunk_length, model_cfg.action_dim)
    fast_ready = False
    rtc_warmed = False
    results: list[dict[str, Any]] = []

    def _make_env() -> SimTaskEnv:
        return SimTaskEnv(
            task=job["abc_task"],
            height=RENDER_HW[0],
            width=RENDER_HW[1],
            camera_keys=tuple(model_cfg.camera_keys),
            prompt=job["prompt"],
            camera_backend="mujoco",
        )

    def _record_episode(
        *,
        seed: int,
        used_seed: int,
        final_eval: dict[str, Any],
        max_reward: float,
        steps: int,
        wall_s: float,
        scene_match: bool | None,
        env_obj: SimTaskEnv,
        states_log: list[np.ndarray],
        obs_states_log: list[np.ndarray],
        actions_log: list[np.ndarray],
    ) -> None:
        success = bool(final_eval.get("ever_success", False))
        ep_row = {
            "seed": int(seed),
            "used_seed": int(used_seed),
            "task": job["abc_task"],
            "success": success,
            "final_success": bool(final_eval.get("success", False)),
            "reward": float(final_eval.get("reward", 0.0)),
            "max_reward": float(max_reward),
            "steps": int(steps),
            "wall_s": round(wall_s, 2),
        }
        if scene_match is not None:
            ep_row["scene_match"] = scene_match
        results.append(ep_row)

        if lowdim:
            with rows_jsonl.open("a") as rf:
                rf.write(json.dumps(ep_row) + "\n")

        if shard_h5 is not None:
            g = shard_h5.create_group(f"ep_{seed}")
            g.create_dataset("states", data=np.asarray(states_log, dtype=np.float64), compression="gzip", compression_opts=4)
            g.create_dataset("actions", data=np.asarray(actions_log, dtype=np.float32), compression="gzip", compression_opts=4)
            obs_g = g.create_group("obs")
            obs_g.create_dataset("state", data=np.asarray(obs_states_log, dtype=np.float32), compression="gzip", compression_opts=4)
            g.attrs["seed"] = int(seed)
            g.attrs["task"] = job["abc_task"]
            g.attrs["success"] = success
            g.attrs["reward"] = float(final_eval.get("reward", 0.0))
            g.attrs["max_reward"] = float(max_reward)
            rdict = env_obj.randomization.to_dict() if hasattr(env_obj.randomization, "to_dict") else (env_obj.randomization or {})
            g.attrs["randomization_json"] = json.dumps(rdict)
            xml = _save_model_xml(env_obj.env, env_obj.env.model)
            if xml:
                g.attrs["model_xml"] = xml

    def _reset_slot(env_obj: SimTaskEnv, seed: int) -> tuple[dict[str, Any], int, bool | None]:
        env_obj.forget_arm_state()
        opts = {"randomization": stored[seed]} if seed in stored else None
        used_seed = int(seed)
        try:
            obs = env_obj.reset(seed=used_seed, options=opts)
        except RandomizationSamplingError:
            if opts is not None:
                raise
            env_obj.forget_arm_state()
            used_seed = int(seed) + 100_000
            if used_seed >= SPLIT_BASE["heldout"] or used_seed in job["requested_seeds"]:
                raise RuntimeError(f"no unused development replacement for seed {seed}")
            obs = env_obj.reset(seed=used_seed, options=None)
        scene_match = None
        if seed in stored:
            actual = env_obj.randomization.to_dict() if hasattr(env_obj.randomization, "to_dict") else env_obj.randomization
            scene_match = bool(actual == stored[seed])
            if not scene_match:
                raise RuntimeError(f"stored randomization mismatch for seed {seed}")
        return obs, used_seed, scene_match

    # Fast batched multi-world path: steps B deterministic CPU MuJoCo worlds concurrently and runs
    # one batched policy.infer() call per chunk (only for synchronous/prefix-conditioned eval; RTC
    # async lead-step overlap uses the single-world path below).
    if batch_worlds > 1 and not use_rtc and len(job["episodes"]) > 1:
        n_slots = min(batch_worlds, len(job["episodes"]))
        envs = [_make_env() for _ in range(n_slots)]
        pool = ThreadPoolExecutor(max_workers=n_slots)
        try:
            ep_list = list(job["episodes"])
            for batch_start in range(0, len(ep_list), n_slots):
                batch_eps = ep_list[batch_start : batch_start + n_slots]
                B = len(batch_eps)
                t0 = time.perf_counter()
                rngs = [np.random.default_rng(int(s) % (2**32)) for s, _ in batch_eps]

                # Reset all B scenes in parallel
                reset_res = list(pool.map(lambda i: _reset_slot(envs[i], batch_eps[i][0]), range(B)))
                obs_list = [r[0] for r in reset_res]
                used_seeds = [r[1] for r in reset_res]
                scene_matches = [r[2] for r in reset_res]

                videos = [None] * B
                for i, (seed, rec) in enumerate(batch_eps):
                    if rec and video_dir is not None:
                        import imageio.v2 as imageio

                        video_dir.mkdir(parents=True, exist_ok=True)
                        w_vid = imageio.get_writer(str(video_dir / f"seed_{seed}.mp4"), fps=30, macro_block_size=1)
                        w_vid.append_data(video_frame(obs_list[i]["images"], model_cfg.camera_keys))
                        videos[i] = w_vid

                states_logs: list[list[np.ndarray]] = [[] for _ in range(B)]
                obs_states_logs: list[list[np.ndarray]] = [[] for _ in range(B)]
                actions_logs: list[list[np.ndarray]] = [[] for _ in range(B)]
                final_evals = [envs[i].evaluate() for i in range(B)]
                max_rewards = [float(fe.get("reward", 0.0)) for fe in final_evals]
                steps_arr = [0] * B
                done = [rollout_over(fe) for fe in final_evals]
                prev_prefixes: list[np.ndarray | None] = [
                    (
                        np.tile(np.asarray(obs_list[i]["state"], dtype=np.float32)[None, :], (prefix_length, 1))
                        if prefix_length
                        else None
                    )
                    for i in range(B)
                ]

                def _step_world(args_w):
                    idx, chunk_acts = args_w
                    env_i = envs[idx]
                    fe = final_evals[idx]
                    mr = max_rewards[idx]
                    st = steps_arr[idx]
                    vid = videos[idx]
                    for act in chunk_acts[:job["max_steps"] - st]:
                        if lowdim:
                            d = env_i.env.data
                            states_logs[idx].append(np.concatenate([[d.time], d.qpos, d.qvel]).copy())
                            obs_states_logs[idx].append(np.asarray(env_i.env.get_state(), dtype=np.float32).copy())
                            actions_logs[idx].append(np.asarray(act, dtype=np.float32).copy())
                        fe = advance(env_i, act)
                        mr = max(mr, float(fe.get("reward", 0.0)))
                        st += 1
                        if vid is not None:
                            vid.append_data(video_frame(env_i.render_cameras(), model_cfg.camera_keys))
                        if rollout_over(fe):
                            break
                    final_evals[idx] = fe
                    max_rewards[idx] = mr
                    steps_arr[idx] = st
                    if rollout_over(fe):
                        done[idx] = True
                    else:
                        obs_list[idx] = env_i.obs()
                        if prefix_length:
                            prev_prefixes[idx] = np.asarray(chunk_acts[-prefix_length:], dtype=np.float32)

                try:
                    for _chunk in range(num_chunks):
                        active = [i for i in range(B) if not done[i]]
                        if not active:
                            break
                        batched_obs = {
                            "state": np.stack([np.asarray(obs_list[i]["state"], dtype=np.float32) for i in active], axis=0),
                            "images": {
                                k: np.stack([np.asarray(obs_list[i]["images"][k], dtype=np.uint8) for i in active], axis=0)
                                for k in model_cfg.camera_keys
                            },
                            "prompt": [obs_list[i].get("prompt", job["prompt"]) for i in active],
                        }
                        batched_noise = np.stack(
                            [rngs[i].standard_normal(action_shape, dtype=np.float32) for i in active], axis=0
                        )
                        batched_prefix = (
                            np.stack([prev_prefixes[i] for i in active], axis=0) if prefix_length else None
                        )
                        batched_actions = policy.infer(
                            batched_obs,
                            noise=batched_noise,
                            action_prefix=batched_prefix,
                            prefix_length=prefix_length,
                        )
                        if batched_actions.ndim == 2:
                            batched_actions = batched_actions[None, ...]
                        step_jobs = [
                            (idx, batched_actions[pos, prefix_length : prefix_length + exec_dim])
                            for pos, idx in enumerate(active)
                        ]
                        list(pool.map(_step_world, step_jobs))
                finally:
                    for v in videos:
                        if v is not None:
                            v.close()

                wall_s = time.perf_counter() - t0
                for i, (seed, _rec) in enumerate(batch_eps):
                    _record_episode(
                        seed=seed,
                        used_seed=used_seeds[i],
                        final_eval=final_evals[i],
                        max_reward=max_rewards[i],
                        steps=steps_arr[i],
                        wall_s=wall_s / B,
                        scene_match=scene_matches[i],
                        env_obj=envs[i],
                        states_log=states_logs[i],
                        obs_states_log=obs_states_logs[i],
                        actions_log=actions_logs[i],
                    )
        finally:
            pool.shutdown(wait=True)
            for e in envs:
                e.close()
            if shard_h5 is not None:
                shard_h5.close()
                shard_tmp.replace(shard_path)
        return results

    env = _make_env()
    try:
        for seed, record_video in _iter_episodes(job):
            t0 = time.perf_counter()
            rng = np.random.default_rng(int(seed) % (2**32))

            def sample_noise() -> np.ndarray:
                return rng.standard_normal(action_shape, dtype=np.float32)

            obs, used_seed, scene_match = _reset_slot(env, seed)

            if cfg.fast_inference and not fast_ready and device.startswith("cuda"):
                policy.enable_fast_inference(
                    compile_mode=cfg.fast_compile_mode,
                    warmup_obs=obs,
                    warmup_noise=np.zeros(action_shape, dtype=np.float32),
                )
                if prefix_length:
                    policy.warmup_rtc(obs, np.zeros(action_shape, dtype=np.float32), prefix_length)
                fast_ready = True

            video = None
            if record_video and video_dir is not None:
                import imageio.v2 as imageio

                video_dir.mkdir(parents=True, exist_ok=True)
                video = imageio.get_writer(str(video_dir / f"seed_{seed}.mp4"), fps=30, macro_block_size=1)
                video.append_data(video_frame(obs["images"], model_cfg.camera_keys))

            states_log: list[np.ndarray] = []
            obs_states_log: list[np.ndarray] = []
            actions_log: list[np.ndarray] = []

            final_eval = env.evaluate()
            max_reward = float(final_eval.get("reward", 0.0))
            steps = 0
            rtc = None
            try:
                action_prefix = None
                if prefix_length:
                    action_prefix = np.tile(np.asarray(obs["state"], dtype=np.float32)[None, :], (prefix_length, 1))
                actions = policy.infer(obs, noise=sample_noise(), action_prefix=action_prefix, prefix_length=prefix_length)
                if use_rtc:
                    if not rtc_warmed:
                        policy.warmup_rtc(obs, np.zeros(action_shape, dtype=np.float32), cfg.rtc_prefix_length)
                        rtc_warmed = True
                    rtc = RTCManager(
                        policy,
                        prefix_length=cfg.rtc_prefix_length,
                        inference_lead_steps=cfg.rtc_inference_lead_steps,
                        execute_chunk_dim=exec_dim,
                    )

                for chunk in range(num_chunks):
                    rtc_started = False
                    lead_index = exec_dim - cfg.rtc_inference_lead_steps
                    executed = actions[prefix_length : prefix_length + min(exec_dim, job["max_steps"] - steps)]
                    for action_index, action in enumerate(executed):
                        if rtc is not None and chunk + 1 < num_chunks and action_index == lead_index:
                            rtc.start(env.obs(), actions, sample_noise())
                            rtc_started = True
                        if lowdim:
                            d = env.env.data
                            states_log.append(np.concatenate([[d.time], d.qpos, d.qvel]).copy())
                            obs_states_log.append(np.asarray(env.env.get_state(), dtype=np.float32).copy())
                            actions_log.append(np.asarray(action, dtype=np.float32).copy())
                        final_eval = advance(env, action)
                        max_reward = max(max_reward, float(final_eval.get("reward", 0.0)))
                        steps += 1
                        if video is not None:
                            video.append_data(video_frame(env.render_cameras(), model_cfg.camera_keys))
                        if rollout_over(final_eval):
                            break
                    if rollout_over(final_eval):
                        break
                    if rtc is None and chunk + 1 < num_chunks:
                        obs = env.obs()
                        if prefix_length:
                            action_prefix = np.asarray(executed[-prefix_length:], dtype=np.float32)
                        actions = policy.infer(
                            obs, noise=sample_noise(), action_prefix=action_prefix, prefix_length=prefix_length
                        )
                    elif rtc_started:
                        actions, _, _ = rtc.get()
            finally:
                if rtc is not None:
                    rtc.close()
                if video is not None:
                    video.close()

            _record_episode(
                seed=seed,
                used_seed=used_seed,
                final_eval=final_eval,
                max_reward=max_reward,
                steps=steps,
                wall_s=time.perf_counter() - t0,
                scene_match=scene_match,
                env_obj=env,
                states_log=states_log,
                obs_states_log=obs_states_log,
                actions_log=actions_log,
            )
    finally:
        env.close()
        if shard_h5 is not None:
            shard_h5.close()
            shard_tmp.replace(shard_path)

    return results


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", default="load_plates_into_dish_rack")
    p.add_argument("--arch", default="abc_dit")
    p.add_argument("--ckpt", default="", help="checkpoint .pt file (or run dir containing checkpoints/last.pt)")
    p.add_argument("--split", default="heldout", choices=("dev", "heldout"))
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--record", type=int, default=0, help="dev split: also save MP4 videos of first K episodes")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--batch-worlds", type=int, default=1,
                   help="batched CPU MuJoCo worlds per GPU worker (used when --no-rtc)")
    p.add_argument("--n-action-steps", type=int, default=DEFAULT_EXECUTE_CHUNK_DIM,
                   help="actions executed per predicted chunk (default 15)")
    p.add_argument("--num-chunks", type=int, help="diagnostic override (default: 3540 control steps)")
    p.add_argument("--rtc", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--rtc-prefix-length", type=int, default=DEFAULT_RTC_PREFIX)
    p.add_argument("--fast-inference", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--prompt", default=None)
    p.add_argument("--scenes", type=Path, default=None, help="held-out scene .npz file")
    p.add_argument("--export-scenes", type=Path, default=None, help="export N scenes to .npz and exit (no policy needed)")
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args()

    if a.export_scenes is not None:
        return _export_scenes(a.task, a.split, a.start, a.n, a.export_scenes.resolve())

    if not a.ckpt or a.out is None:
        p.error("--ckpt and --out are required unless --export-scenes is given")

    ckpt = Path(a.ckpt).expanduser().resolve()
    if ckpt.is_dir():
        for cand in (ckpt / "checkpoints" / "last.pt", ckpt / "last.pt"):
            if cand.is_file():
                ckpt = cand
                break
    if not ckpt.is_file():
        raise SystemExit(f"checkpoint not found: {ckpt}")

    meta = resolve_task(a.task)
    prompt = a.prompt or evaluation_prompt(a.task, ckpt)
    chunks = chunk_budget(a.n_action_steps, a.rtc_prefix_length if a.rtc else 0, a.num_chunks)
    max_steps = CONTROL_STEPS if a.num_chunks is None else chunks * a.n_action_steps
    out_path = a.out.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if a.split == "heldout" and a.scenes is None:
        default_settings = {
            "sweep_away_paper_scraps_from_table": "abc_sim_sweep_dit",
            "load_plates_into_dish_rack": "abc_sim_load_plates_dit",
        }
        if meta["abc_task"] in default_settings:
            a.scenes = scene_io.default_path(default_settings[meta["abc_task"]])
        if a.scenes is None or not a.scenes.is_file():
            raise SystemExit("ABC held-out evaluation requires a frozen scene file (--scenes FILE)")
    if a.scenes is not None:
        seeds, stored = _load_stored_scenes(a.scenes.resolve(), a.start, a.n, task=meta["abc_task"], split=a.split)
    else:
        seeds, stored = split_seeds(a.split, a.start, a.n), {}

    is_dev = a.split == "dev"
    rollout_dir = str(out_path.parent / "rollouts") if is_dev else ""
    video_dir = str(out_path.with_suffix("")) + "_videos" if (is_dev and a.record > 0) else ""

    episodes = [(s, is_dev and i < a.record) for i, s in enumerate(seeds)]
    workers = max(1, min(int(a.workers), len(episodes)))
    shards: list[list[tuple[int, bool]]] = [[] for _ in range(workers)]
    for i, ep in enumerate(episodes):
        shards[i % workers].append(ep)

    gpus = visible_gpu_ids()
    jobs = [
        {
            "shard": w,
            "gpu_id": gpus[w % len(gpus)] if gpus else None,
            "batch_worlds": int(a.batch_worlds),
            "ckpt": str(ckpt),
            "policy_kind": "dit" if a.arch == "abc_dit" else ("vla" if a.arch == "abc_vla" else "auto"),
            "abc_task": meta["abc_task"],
            "prompt": prompt,
            "execute_chunk_dim": int(a.n_action_steps),
            "num_chunks": chunks,
            "max_steps": max_steps,
            "requested_seeds": set(seeds),
            "rtc": bool(a.rtc),
            "rtc_prefix_length": int(a.rtc_prefix_length),
            "fast_inference": bool(a.fast_inference),
            "device": a.device,
            "rollout_dir": rollout_dir,
            "video_dir": video_dir,
            "out_dir": str(out_path.parent),
            "episodes": sh,
            "stored": {s: stored[s] for s, _ in sh if s in stored},
        }
        for w, sh in enumerate(shards)
        if sh
    ]

    t0 = time.time()
    use_queue = len(jobs) > 1 and (bool(a.rtc) or int(a.batch_worlds) <= 1)
    if len(jobs) == 1:
        rows = _rollout_worker(jobs[0])
    elif use_queue:
        ctx = mp.get_context("spawn")
        with ctx.Manager() as mgr:
            q = mgr.Queue()
            for ep in episodes:
                q.put(ep)
            for _ in jobs:
                q.put(None)
            for j in jobs:
                j["queue"] = q
                j["stored"] = stored
            with ctx.Pool(len(jobs)) as pool:
                rows = [r for sub in pool.map(_rollout_worker, jobs) for r in sub]
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(len(jobs)) as pool:
            rows = [r for sub in pool.map(_rollout_worker, jobs) for r in sub]

    order = {s: i for i, s in enumerate(seeds)}
    rows.sort(key=lambda r: order.get(int(r["seed"]), 0))
    if [r["seed"] for r in rows] != seeds:
        raise RuntimeError("incomplete or duplicate evaluation rows")
    if stored and not all(r.get("scene_match") and r["used_seed"] == r["seed"] for r in rows):
        raise RuntimeError("evaluation did not replay the stored scenes")
    n_tot = len(rows)
    n_succ = sum(1 for r in rows if r["success"])
    summary = {
        "benchmark": "abc_sim",
        "task": meta["abc_task"],
        "arch": a.arch,
        "ckpt": str(ckpt),
        "split": a.split,
        "prompt": prompt,
        "n_action_steps": int(a.n_action_steps),
        "rtc": bool(a.rtc),
        "rtc_prefix_length": a.rtc_prefix_length if a.rtc else 0,
        "max_steps": max_steps,
        "scenes_sha256": hashlib.sha256(a.scenes.read_bytes()).hexdigest() if stored else None,
        "scene_mismatches": 0 if stored else None,
        "n": n_tot,
        "successes": n_succ,
        "success": round(n_succ / n_tot, 6) if n_tot else 0.0,
        "mean_max_progress": round(float(np.mean([r["max_reward"] for r in rows])), 6) if rows else 0.0,
        "seeds": [int(r["seed"]) for r in rows],
        "per_episode": rows,
        "wall_s": round(time.time() - t0, 2),
    }
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"eval {meta['abc_task']} ({a.split}): {n_succ}/{n_tot} ({100.0 * summary['success']:.1f}%) "
        f"mean_max_progress={summary['mean_max_progress']:.3f} -> {out_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
