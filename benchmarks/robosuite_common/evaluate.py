"""Shared evaluation for robosuite-family benchmarks (robomimic, MimicGen).

    eval.py --task TASK --arch ARCH --ckpt PATH --split dev|heldout --n 200 [--start 0] [--record K]
            [--video DIR [--n-videos K]] [--workers W] [--n-action-steps K] [--device cpu|cuda] --out RESULT.json

Episode i uses scene seed BASE + start + i (heldout: 2,000,000; dev: 1,000,000). --scenes FILE runs the scenes of a
held-out scene file (evaluation/heldout_scenes/<setting>.npz) instead: each episode is reset with the file's seed, its initial
simulator state is compared with the stored one (`scene_match`) and restored from the file if it differs.
--export-scenes FILE writes such a file for the split's scenes (no policy needed). Rollouts run on CPU
(one process per worker, torch 1 thread); policy actions are deterministic given the scene seed
because numpy/torch are reseeded per episode. Horizon = the benchmark's official rollout horizon.

Records (dev split only; the held-out split keeps nothing but the result): every episode's low-dimensional record,
<out stem>_record/seed<S>.npz (states [T+1] = MuJoCo flattened states from the reset on, actions [T], success), which
agent/controller/npz_to_rollouts.py turns into <out dir>/rollouts/shard_00.hdf5 for the failure analysis (and fx video,
which renders from the states); --record K additionally renders an agentview mp4 of the first K episodes
(<out stem>_record/seed<S>_{ok,fail}.mp4). --video DIR renders the same agentview mp4 of the first --n-videos K
episodes of either split into DIR. Videos are rendered after each step and do not change the rollout or its result.
Every file is written under a temporary name and renamed when complete.
"""

from __future__ import annotations

import argparse
import datetime
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

SPLIT_BASE = {"heldout": 2_000_000, "dev": 1_000_000}
HELDOUT_SCENES = 200  # held-out scenes 2,000,000-2,000,199
REPO = Path(__file__).resolve().parents[2]


# ---- policies: arch -> loader(ckpt) returning an object with start_episode() and __call__(obs) -> action
def _load_bcrnn(ckpt):
    """-> (policy, env_kwargs). Image policies get their cameras and image size from the checkpoint."""
    import robomimic.utils.file_utils as FileUtils
    import torch
    policy, ckpt_dict = FileUtils.policy_from_checkpoint(ckpt_path=ckpt, device=torch.device("cpu"), verbose=False)
    shapes = ckpt_dict["shape_metadata"]["all_shapes"]
    rgb = [k for k in ckpt_dict["shape_metadata"]["all_obs_keys"] if k.endswith("_image")]
    if not rgb:
        return policy, {}
    return policy, {"obs": "image", "cameras": [k[: -len("_image")] for k in rgb], "size": int(shapes[rgb[0]][-1]),
                    "policy_obs": True}


def _load_lerobot(ckpt):
    """LeRobot policies (DP): policies/lerobot/robosuite_policy.py.
    Cameras, image size, state keys and task string come from the checkpoint's policy.json / dataset."""
    sys.path.insert(0, str(REPO))
    from policies.lerobot.robosuite_policy import load
    return load(ckpt)


class _Act:
    """ACT checkpoint (policies/act/train_image_act.py) through policies/act/image_act_policy.py: the chunk is
    executed open-loop for n_action_steps actions (recipe default 20; N_ACTION_STEPS overrides), ImageNet
    normalisation as in training."""

    def __init__(self, ckpt):
        os.environ["POLICY_CKPT"] = ckpt
        os.environ["POLICY_DEVICE"] = os.environ.get("POLICY_DEVICE", "cpu")
        os.environ["ACT_N_ACTION_STEPS"] = os.environ.get("N_ACTION_STEPS") or "20"
        sys.path.insert(0, str(REPO))
        from policies.act.image_act_policy import Policy
        self.p = Policy()
        self.p.flip = False  # rsenv.Env returns upright dataset-convention frames

    def start_episode(self):
        self.p.reset()

    def __call__(self, ob):
        return self.p.act(ob, {})


def _load_act(ckpt):
    c = os.path.realpath(ckpt) if os.path.isfile(ckpt) else str(Path(ckpt) / "checkpoints" / "last.pt")
    c = os.path.realpath(c)
    pol = _Act(c)
    cams = [k[: -len("_image")] for k in pol.p.image_keys]
    return pol, {"obs": "image", "cameras": cams, "size": int(os.environ.get("IMAGE_SIZE", "224"))}


class _FrameStack:
    """A robomimic policy trained with train.frame_stack = K (BC-Transformer) sees the last K observations stacked on
    a leading axis, the first observation repeated at reset: robomimic's FrameStackWrapper, done on the policy side."""

    def __init__(self, policy, k):
        self.policy, self.k, self.hist = policy, int(k), []

    def start_episode(self):
        self.policy.start_episode()
        self.hist = []

    def __call__(self, ob):
        import numpy as np
        if not self.hist:
            self.hist = [ob] * self.k
        else:
            self.hist = self.hist[1:] + [ob]
        return self.policy(ob={key: np.stack([h[key] for h in self.hist], axis=0) for key in ob})


def _load_bctransformer(ckpt):
    import json
    policy, kw = _load_bcrnn(ckpt)
    import torch
    cfg = json.loads(torch.load(ckpt, map_location="cpu", weights_only=False)["config"])
    return _FrameStack(policy, cfg["train"]["frame_stack"]), kw


# other policies: add a loader with the same interface
POLICY_LOADERS = {"bcrnn": _load_bcrnn, "bctransformer": _load_bctransformer, "act": _load_act, "dp": _load_lerobot}


def _sha(text: str) -> str:
    import hashlib
    return hashlib.sha256(text.encode()).hexdigest()


def _worker(job):
    (bench, bench_dir, task, horizon, needs_mimicgen, arch, ckpt, seeds, record, rec_dir, video_dir, stored) = job
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import numpy as np
    import torch
    torch.set_num_threads(1)
    sys.path.insert(0, str(REPO))
    from benchmarks.robosuite_common.rsenv import Env, load_task_meta
    policy, env_kw = POLICY_LOADERS[arch](ckpt)
    video = record & set(seeds)          # --record K / --n-videos K: these episodes get an agentview mp4 (rendering only for them)
    env = Env(task, load_task_meta(bench_dir, task), horizon, needs_mimicgen=needs_mimicgen,
              render=bool(video), **env_kw)
    out = []
    for seed in seeds:
        rec = rec_dir is not None        # low-dim record of every dev episode
        vid = seed in video
        np.random.seed(seed % (2 ** 32))
        torch.manual_seed(seed)
        obs = env.reset(seed)
        match = None
        if stored is not None:   # --scenes: the stored initial state (and MuJoCo model) of this scene
            ref, xml = stored[seed]
            cur = env.get_state()
            same_model = _sha(env.env.sim.model.get_xml()) == _sha(xml)
            match = bool(same_model and cur.shape == ref.shape and np.allclose(cur, ref, rtol=0, atol=1e-9))
            if not match:
                env._rm.reset_to({"states": ref} if same_model else {"model": xml, "states": ref})
                obs = env.observation()
        policy.start_episode()
        frames, states, actions = [], [env.get_state()], []
        t0, ok, steps = time.time(), False, 0
        for steps in range(1, horizon + 1):
            a = policy(ob=obs)
            obs, done, info = env.step(a)
            if vid:
                frames.append(env.render("agentview", 256, 256))
            if rec:
                states.append(env.get_state())
                actions.append(np.asarray(a))
            if info["success"]:
                ok = True
                break
            if done:
                break
        row = {"seed": int(seed), "success": bool(ok), "steps": int(steps), "sec": round(time.time() - t0, 2)}
        if match is not None:
            row["scene_match"] = match
        out.append(row)
        if rec:
            os.makedirs(rec_dir, exist_ok=True)
            tmp = os.path.join(rec_dir, f".tmp_seed{seed}.npz")   # renamed when complete (readers never see half a file)
            with open(tmp, "wb") as fh:
                np.savez_compressed(fh, states=np.array(states), actions=np.array(actions), success=ok)
            os.replace(tmp, os.path.join(rec_dir, f"seed{seed}.npz"))
        if vid:
            try:
                import imageio
                name = f"seed{seed}_{'ok' if ok else 'fail'}.mp4"
                os.makedirs(video_dir, exist_ok=True)
                imageio.mimsave(os.path.join(video_dir, ".tmp_" + name), frames, fps=20)
                os.replace(os.path.join(video_dir, ".tmp_" + name), os.path.join(video_dir, name))
            except Exception as e:  # noqa: BLE001
                print(f"video for seed {seed} not written: {e}", flush=True)
    return out


def _eval_gpu():
    """GPU used for rendering (MuJoCo EGL picks the first visible device); 'cpu' when no GPU is visible."""
    import subprocess
    vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    if vis == "" or os.environ.get("MUJOCO_GL") not in ("egl", None):
        return "cpu"
    try:
        idx = (vis or "0").split(",")[0]
        name = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader", "-i", idx],
                              capture_output=True, text=True, timeout=30).stdout.strip()
        return name or "cpu"
    except Exception:  # noqa: BLE001
        return "cpu"


SUCCESS = "the task's success check (robomimic EnvRobosuite.is_success()['task']) at any step; the episode ends there"


def _versions() -> dict:
    out = {}
    for m in ("robosuite", "robomimic", "mimicgen", "mujoco", "numpy"):
        try:
            out[m] = __import__(m).__version__
        except Exception:  # noqa: BLE001
            pass
    return out


def export_scenes(bench, bench_dir, task, horizon, needs_mimicgen, seeds, out, setting=None):
    """The initial simulator state (sim.get_state().flatten() right after the seeded reset) and the MuJoCo model XML
    hash of every scene."""
    import numpy as np
    sys.path.insert(0, str(REPO))
    from benchmarks import scenes as S
    from benchmarks.robosuite_common.rsenv import Env, load_task_meta
    env = Env(task, load_task_meta(bench_dir, task), horizon, needs_mimicgen=needs_mimicgen)
    states, xml_sha, xmls = [], [], []
    for seed in seeds:
        env.reset(seed)
        states.append(env.get_state())
        xml = env.env.sim.model.get_xml()
        xml_sha.append(S.sha256_text(xml))
        xmls.append(xml)
    meta = {"setting": setting, "benchmark": bench, "task": task, "split": "heldout", "n": len(seeds),
            "seeds": f"{seeds[0]:,}-{seeds[-1]:,}", "horizon": horizon, "success": SUCCESS,
            "env_args": f"benchmarks/{bench}/tasks/{task}.env.json", "versions": _versions(),
            "reset": "np.random.seed(seed); random.seed(seed); EnvRobosuite.reset() (benchmarks/robosuite_common/rsenv.py)",
            "arrays": {"states": "float64 [N, D]: env.sim.get_state().flatten() right after the seeded reset "
                                 "(time, qpos, qvel); restore with sim.set_state_from_flattened + sim.forward",
                       "model_xml_sha256": "sha256 of env.sim.model.get_xml() of each scene",
                       "model_xml": "str [N]: env.sim.model.get_xml() of each scene (restore with EnvRobosuite.reset_to"
                                    "({'model': xml, 'states': state}) when the seeded reset builds another model)"}}
    p = S.save(out, seeds, meta, states=np.stack(states), model_xml_sha256=np.array(xml_sha), model_xml=np.array(xmls))
    print(f"wrote {len(seeds)} scenes -> {p}")


def main(bench: str, bench_dir: str, horizons: dict, needs_mimicgen: bool, argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", required=True, choices=sorted(horizons))
    p.add_argument("--arch", required=True, choices=sorted(POLICY_LOADERS))
    p.add_argument("--ckpt", required=True)
    p.add_argument("--split",  # heldout = the held-out evaluation scenes
                   required=True, choices=["dev", "heldout"])
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--record", type=int, default=0, help="also render an agentview video of the first K episodes (dev; every dev episode keeps its low-dim record)")
    p.add_argument("--video", default=None, metavar="DIR",
                   help="render an agentview mp4 of the first --n-videos episodes into DIR (either split)")
    p.add_argument("--n-videos", type=int, default=3, help="episodes rendered with --video")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", required=True)
    p.add_argument("--n-action-steps", type=int, default=0,
                   help="chunked policies (ACT, DP): actions executed per predicted chunk (0 = the checkpoint's own)")
    p.add_argument("--device", default="cpu", help="image policy device in each worker (cpu | cuda)")
    p.add_argument("--scenes", default=None, help="held-out scene file (evaluation/heldout_scenes/<setting>.npz) to run")
    p.add_argument("--export-scenes", default=None, metavar="FILE", help="write the split's scenes to FILE and exit")
    p.add_argument("--setting", default=None, help="setting id recorded in an exported scene file")
    a = p.parse_args(argv)
    # read by the policy loaders in the spawned workers
    os.environ["POLICY_DEVICE"] = a.device
    os.environ["N_ACTION_STEPS"] = str(a.n_action_steps or "")
    if a.split == "heldout" and a.start + a.n > HELDOUT_SCENES:
        p.error(f"held-out split has {HELDOUT_SCENES} scenes (2,000,000-{2_000_000 + HELDOUT_SCENES - 1})")
    base = SPLIT_BASE[a.split]
    seeds = [base + a.start + i for i in range(a.n)]
    stored = None
    if a.export_scenes:
        return export_scenes(bench, bench_dir, a.task, horizons[a.task], needs_mimicgen, seeds, a.export_scenes,
                             a.setting)
    if a.scenes:
        sys.path.insert(0, str(REPO))
        from benchmarks import scenes as S
        sc = S.load(a.scenes)
        if sc["meta"].get("task") != a.task:
            p.error(f"{a.scenes} holds scenes of task {sc['meta'].get('task')}, not {a.task}")
        idx = S.select(sc, a.start, a.n)
        seeds = [int(sc["seeds"][i]) for i in idx]
        stored = {int(sc["seeds"][i]): (sc["states"][i], str(sc["model_xml"][i])) for i in idx}
    # dev: every episode's low-dim record (+ videos of the first --record K); heldout: no records at all
    record = set(seeds[: a.record]) if a.split != "heldout" else set()
    rec_dir = str(Path(a.out).with_suffix("")) + "_record" if a.split != "heldout" else None
    video_dir = rec_dir
    if a.video:   # --video DIR: videos of the first --n-videos episodes, in DIR
        record, video_dir = set(seeds[: a.n_videos]), os.path.abspath(a.video)
    horizon = horizons[a.task]
    W = max(1, min(a.workers, len(seeds)))
    chunks = [seeds[i::W] for i in range(W)]
    jobs = [(bench, bench_dir, a.task, horizon, needs_mimicgen, a.arch, os.path.abspath(a.ckpt), c,
             record, rec_dir, video_dir, None if stored is None else {sd: stored[sd] for sd in c}) for c in chunks]
    t0 = time.time()
    with mp.get_context("spawn").Pool(W) as pool:
        eps = [e for part in pool.map(_worker, jobs) for e in part]
    eps.sort(key=lambda e: e["seed"])
    k = sum(e["success"] for e in eps)
    result = {"benchmark": bench, "task": a.task, "arch": a.arch, "ckpt": os.path.abspath(a.ckpt),
              "split": a.split, "n": len(eps), "success": round(k / len(eps), 4), "successes": k,
              "seeds": [seeds[0], seeds[-1]], "horizon": horizon, "per_episode": eps,
              "eval_gpu": _eval_gpu(),
              "n_action_steps": a.n_action_steps or (20 if a.arch == "act" else None),
              "policy_device": a.device if a.arch not in ("bcrnn", "bctransformer") else "cpu",
              "date": datetime.date.today().isoformat(), "scenes": a.scenes and os.path.abspath(a.scenes),
              "scene_mismatches": None if stored is None else sum(not e.get("scene_match", True) for e in eps),
              "wall_min": round((time.time() - t0) / 60, 1)}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(result, open(a.out, "w"), indent=1)
    print(f"{bench}/{a.task} {a.arch} {a.split}: {k}/{len(eps)} = {k / len(eps):.3f}  ({result['wall_min']} min)")
    return result
