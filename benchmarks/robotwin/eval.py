"""Evaluate a RoboTwin policy checkpoint on split seeds and write RESULT.json.

  python -m benchmarks.robotwin.eval --task TASK --arch dp --ckpt PATH/600.ckpt --split dev|heldout --n N [--start 0]
      [--workers W] [--gpus 0,1] [--n-action-steps K] [--record K] [--task-config demo_clean] --out RESULT.json
  python -m benchmarks.robotwin.eval --task TASK --arch pi05 --ckpt HOST:PORT --ckpt-label CKPT_DIR --split heldout50 ...
      (one task against a running policy/openpi server; the multi-task protocol is eval_pi05.py)
  python -m benchmarks.robotwin.eval --task multitask --arch pi05 --ckpt CKPT_STEP_DIR --split dev|heldout ...
      (forwarded to eval_pi05.py)

Policies: RoboTwin's own policy code (policy/DP, policy/pi05), used through deploy_policy's eval / reset_model as
script/eval_policy.py does.
  --arch dp   : --ckpt is a .ckpt file written by policy/DP/train.py (policies/dp_robotwin: <run>/dp/policy/DP/
                checkpoints/<task>-run-<N>-<seed>/600.ckpt). --n-action-steps K: actions executed open-loop per
                predicted chunk (official 6 from robot_dp_14.yaml; 1..6).
  --arch pi05 : --ckpt is HOST:PORT of policies/openpi/serve.py; --n-action-steps = pi0_step (default 50 from
                policy/pi05/deploy_policy.yml).

Episode protocol = script/eval_policy.py: same step limit (task_config/_eval_step_limit.yml), same success test
(TASK_ENV.eval_success, set by take_action when check_success holds), an "unseen" instruction chosen per episode
from the privileged code's episode info. Seeds: splits/<task>_<split>.json holds only seeds RoboTwin's privileged code solves (the
filter eval_policy.py applies on the fly). heldout = the first 200 privileged-code-solvable seeds from 2,000,000; dev = from
1,000,000 (built by code_check.py on first use); heldout50 / dev50 = 50 per task from 9,000,000 / 9,100,000
(multi-task setting, shipped); official = from 100000 (eval_policy.py, seed 0).
Records: every episode of a non-held-out split (dev, dev50, official) keeps its low-dimensional per-step record in
<RESULT>_steps/shard<k>.hdf5 (data/demo_<seed>: actions, states = flat sim state, obs/qpos, attrs seed, success, steps,
state_layout; the controller links it as rollouts/ for the failure analysis); --record K adds, for the first K
episodes, obs/head_camera_jpeg and head-camera mp4s. A shard is written as shard<k>.hdf5.part and renamed when its
worker ends (a reader never sees a partial file). Held-out splits (heldout, heldout50) record nothing.
"""
from __future__ import annotations

import argparse
import datetime
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rt_common  # noqa: E402


def split_seeds(task: str, split: str, need: int, gpus=None, workers: int = 1) -> list[int]:
    """The split's privileged-code-solvable seeds (first `need`). Built here on first use, by the code check
    eval_policy.py runs (code_check.py --make-split), then cached in splits/<task>_<split>.json."""
    p = os.path.join(HERE, "splits", f"{task}_{split}.json")
    if split in ("heldout50", "dev50"):   # multi-task setting: 50 per task from 9,000,000 / 9,100,000; shipped
        return json.load(open(p))["seeds"]
    if not os.path.exists(p) or len(json.load(open(p))["seeds"]) < need:
        cmd = [sys.executable, os.path.join(HERE, "code_check.py"), task, "--make-split", split,
               "--count", str(max(need, 200) if split == "heldout" else need), "--workers", str(workers)]
        if gpus:
            cmd += ["--gpus", ",".join(gpus)]
        subprocess.run(cmd, check=True)
    return json.load(open(p))["seeds"]


class StepRecorder:
    """Records every policy step of an episode: the action sent, the robot joint state, the flat sim state
    (rt_common.state_layout) and, with frames=True, the head-camera frame (JPEG), into one HDF5 group per episode."""

    def __init__(self, env, frames: bool = False):
        self.env, self.rows = env, []
        orig = type(env).take_action

        def take_action(action, action_type="qpos", _orig=orig):
            if env.take_action_cnt < env.step_lim and not env.eval_success:
                img = env.now_obs.get("observation", {}).get("head_camera", {}).get("rgb") if (frames and env.now_obs) else None
                self.rows.append({
                    "action": np.asarray(action, dtype=np.float32),
                    "qpos": np.asarray(env.robot.get_left_arm_jointState() + env.robot.get_right_arm_jointState(),
                                       dtype=np.float32),
                    "state": rt_common.get_flat_state(env),
                    "img": None if img is None else cv2.imencode(".jpg", img[:, :, ::-1])[1].tobytes()})
            return _orig(env, action, action_type)
        env.take_action = take_action

    def write(self, f, seed, rec, layout):
        import h5py
        g = f.create_group(f"data/demo_{seed}")
        if self.rows:
            g.create_dataset("actions", data=np.stack([r["action"] for r in self.rows]), compression="gzip", compression_opts=1)
            g.create_dataset("states", data=np.stack([r["state"] for r in self.rows]), compression="gzip", compression_opts=1)
            o = g.create_group("obs")
            o.create_dataset("qpos", data=np.stack([r["qpos"] for r in self.rows]))
            if self.rows[0]["img"] is not None:
                ds = o.create_dataset("head_camera_jpeg", (len(self.rows),), dtype=h5py.vlen_dtype(np.uint8))
                for i, r in enumerate(self.rows):
                    ds[i] = np.frombuffer(r["img"], np.uint8)
        g.attrs.update(seed=seed, success=bool(rec["success"]), steps=int(rec["steps"]),
                       num_samples=len(self.rows), state_layout=json.dumps(layout))


class _Pi05Client:
    """RoboTwin policy/pi05 PI0 (pi_model.py) with the model behind an openpi websocket server (policies/openpi/serve.py,
    same create_trained_policy call): identical observation window (CHW uint8 head/right/left cameras, 14-d state,
    prompt) and action chunk use."""

    def __init__(self, server: str, pi0_step: int):
        from openpi_client import websocket_client_policy
        host, port = server.rsplit(":", 1)
        self.policy = websocket_client_policy.WebsocketClientPolicy(host=host, port=int(port))
        self.pi0_step = int(pi0_step)
        self.instruction = None
        self.observation_window = None

    def set_language(self, instruction):
        self.instruction = instruction

    def update_observation_window(self, img_arr, state):
        import numpy as np
        img_front, img_right, img_left = (np.transpose(img_arr[i], (2, 0, 1)) for i in range(3))
        self.observation_window = {"state": state,
                                   "images": {"cam_high": img_front, "cam_left_wrist": img_left,
                                              "cam_right_wrist": img_right},
                                   "prompt": self.instruction}

    def get_action(self):
        return self.policy.infer(self.observation_window)["actions"]

    def reset_obsrvationwindows(self):
        self.instruction = None
        self.observation_window = None


class _Pi05Deploy:
    """policy/pi05/deploy_policy.py encode_obs / eval / reset_model, verbatim logic."""

    @staticmethod
    def encode_obs(observation):
        return ([observation["observation"]["head_camera"]["rgb"], observation["observation"]["right_camera"]["rgb"],
                 observation["observation"]["left_camera"]["rgb"]], observation["joint_action"]["vector"])

    @classmethod
    def eval(cls, TASK_ENV, model, observation):
        if model.observation_window is None:
            model.set_language(TASK_ENV.get_instruction())
        rgb, state = cls.encode_obs(observation)
        model.update_observation_window(rgb, state)
        actions = model.get_action()[:model.pi0_step]
        for action in actions:
            TASK_ENV.take_action(action)
            observation = TASK_ENV.get_obs()
            rgb, state = cls.encode_obs(observation)
            model.update_observation_window(rgb, state)

    @staticmethod
    def reset_model(model):
        model.reset_obsrvationwindows()


def build_model(arch: str, ckpt: str, task: str, task_config: str, args: dict, n_action_steps=None):
    import yaml
    if arch == "pi05":
        # ckpt = "host:port" of a running policies/openpi/serve.py; pi0_step from policy/pi05/deploy_policy.yml (50)
        usr = yaml.safe_load(open(os.path.join(rt_common.ROBOTWIN_ROOT, "policy/pi05/deploy_policy.yml")))
        ps = usr["pi0_step"] if n_action_steps is None else int(n_action_steps)
        if not 1 <= ps <= 50:
            raise SystemExit("--n-action-steps for pi05 must be 1..50 (action horizon 50)")
        return _Pi05Deploy, _Pi05Client(ckpt, ps)
    usr = yaml.safe_load(open(os.path.join(rt_common.ROBOTWIN_ROOT, "policy/DP/deploy_policy.yml")))
    usr.update(task_name=task, task_config=task_config)
    usr["left_arm_dim"] = len(args["left_embodiment_config"]["arm_joints_name"][0])
    usr["right_arm_dim"] = len(args["right_embodiment_config"]["arm_joints_name"][1])
    import importlib
    mod = importlib.import_module("DP")
    from DP.dp_model import DP
    cfg = yaml.safe_load(open(os.path.join(
        rt_common.ROBOTWIN_ROOT, f"policy/DP/diffusion_policy/config/robot_dp_"
        f"{usr['left_arm_dim'] + usr['right_arm_dim'] + 2}.yaml")))
    # official: n_action_steps from robot_dp_14.yaml (6) = actions executed open-loop per predicted chunk
    # (horizon 8, n_obs 3 -> at most 6)
    nas = cfg["n_action_steps"] if n_action_steps is None else int(n_action_steps)
    if not 1 <= nas <= cfg["horizon"] - cfg["n_obs_steps"] + 1:
        raise SystemExit(f"--n-action-steps must be 1..{cfg['horizon'] - cfg['n_obs_steps'] + 1}")
    model = DP(os.path.abspath(ckpt), n_obs_steps=cfg["n_obs_steps"], n_action_steps=nas)
    return mod, model


def worker(job):
    task, arch, ckpt, task_config, seeds, gpu, record_dir, frame_seeds, code_dir, steps_path, nas = job
    if gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    rt_common.enter_robotwin()
    import numpy as np
    from generate_episode_instructions import generate_episode_descriptions
    TaskCls = rt_common.load_task_class(task, code_dir)
    args = rt_common.task_args(task, task_config, eval_mode=True, render_freq=0)
    mod, model = build_model(arch, ckpt, task, task_config, args, nas)
    env = TaskCls()
    out = []
    sf = None
    if steps_path:
        import h5py
        sf = h5py.File(steps_path + ".part", "w")   # renamed to steps_path when the worker ends
    for i, seed in enumerate(seeds):
        t0 = time.time()
        rec = {"seed": seed, "success": False, "steps": 0}
        try:
            # privileged code pass first, as eval_policy.py does: its episode info drives the instruction text
            env.setup_demo(now_ep_num=i, seed=seed, is_test=True, **dict(args, need_plan=True, save_data=False))
            info = env.play_once()
            env.close_env()
            ep_args = dict(args)
            if record_dir and seed in frame_seeds:
                vd = os.path.join(record_dir, f"seed{seed}")
                os.makedirs(vd, exist_ok=True)
                ep_args["eval_video_save_dir"] = vd
            env.setup_demo(now_ep_num=i, seed=seed, is_test=True, **ep_args)
            res = generate_episode_descriptions(task, [info["info"]], 1)
            env.set_instruction(instruction=np.random.choice(res[0]["unseen"]))
            ff = None
            if env.eval_video_path is not None:
                w, h = args["head_camera_w"], args["head_camera_h"]
                ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pixel_format",
                                       "rgb24", "-video_size", f"{w}x{h}", "-framerate", "10", "-i", "-",
                                       "-pix_fmt", "yuv420p", "-vcodec", "libx264", "-crf", "23",
                                       f"{env.eval_video_path}/episode.mp4"], stdin=subprocess.PIPE)
                env._set_eval_video_ffmpeg(ff)
            recorder = StepRecorder(env, frames=seed in frame_seeds) if sf is not None else None
            mod.reset_model(model)
            while env.take_action_cnt < env.step_lim:
                obs = env.get_obs()
                mod.eval(env, model, obs)
                if env.eval_success:
                    break
            rec["success"] = bool(env.eval_success)
            rec["steps"] = int(env.take_action_cnt)
            if recorder is not None:
                recorder.write(sf, seed, rec, rt_common.state_layout(env))
                del env.take_action
            if ff is not None:
                env._del_eval_video_ffmpeg()
            env.close_env(clear_cache=((i + 1) % args["clear_cache_freq"] == 0))
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {e}"[:300]
            try:
                env.close_env()
            except Exception:
                pass
        rec["wall_s"] = round(time.time() - t0, 1)
        print(json.dumps(rec), flush=True)
        out.append(rec)
    if sf is not None:
        sf.close()
        os.replace(steps_path + ".part", steps_path)
    return out


def main():
    if "--task" in sys.argv and sys.argv[sys.argv.index("--task") + 1:][:1] == ["multitask"]:
        import eval_pi05
        return eval_pi05.main()
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--arch", required=True, choices=["dp", "pi05"])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--ckpt-label", default=None, help="what to record as ckpt in the result (pi05: the served checkpoint dir)")
    ap.add_argument("--split",  # heldout = the held-out evaluation scenes
                   default="dev", choices=["dev", "heldout", "official", "heldout50", "dev50"])
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--gpus", default=None, help="comma list; workers are spread over these (default: inherit)")
    ap.add_argument("--record", type=int, default=0, help="also keep head-camera frames + videos of the first K episodes")
    ap.add_argument("--no-steps", action="store_true", help="do not write the per-step episode file")
    ap.add_argument("--n-action-steps", type=int, default=None,
                    help="actions executed per predicted chunk (dp: default 6, 1..6; pi05: default 50, 1..50)")
    ap.add_argument("--task-config", default="demo_clean")
    ap.add_argument("--code-dir", default=None, help="only changes the privileged code pre-pass (instruction text)")
    ap.add_argument("--condition", default="")
    ap.add_argument("--data", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    gpus = a.gpus.split(",") if a.gpus else [None]
    seeds = split_seeds(a.task, a.split, a.start + a.n, [g for g in gpus if g], max(1, a.workers))[a.start:a.start + a.n]
    if len(seeds) < a.n:
        raise SystemExit(f"split {a.split} has only {len(seeds)} seeds from {a.start}")
    out_path = os.path.abspath(a.out)
    rec_dir = os.path.splitext(out_path)[0] + "_videos" if a.record else None
    W = max(1, min(a.workers, len(seeds)))
    # the low-dimensional record of every episode, on every split but the hidden held-out scenes
    steps_dir = None if (a.no_steps or a.split in ("heldout", "heldout50")) else os.path.splitext(out_path)[0] + "_steps"
    frame_seeds = set() if a.split in ("heldout", "heldout50") else set(seeds[:max(0, a.record)])
    if steps_dir:
        os.makedirs(steps_dir, exist_ok=True)
    chunks = [seeds[k::W] for k in range(W)]
    ckpt = a.ckpt if a.arch == "pi05" else os.path.abspath(a.ckpt)     # pi05: host:port of the policy server
    jobs = [(a.task, a.arch, ckpt, a.task_config, c, gpus[k % len(gpus)], rec_dir, frame_seeds, a.code_dir,
             os.path.join(steps_dir, f"shard{k}.hdf5") if steps_dir else None, a.n_action_steps)
            for k, c in enumerate(chunks)]
    if W == 1:
        results = [worker(jobs[0])]
    else:
        with mp.get_context("spawn").Pool(W) as pool:
            results = pool.map(worker, jobs)
    per = sorted((r for rs in results for r in rs), key=lambda r: seeds.index(r["seed"]))
    succ = sum(r["success"] for r in per)
    res = {"benchmark": "robotwin2", "task": a.task, "arch": a.arch, "ckpt": a.ckpt_label or ckpt,
           "split": a.split, "n": len(per), "success": round(succ / max(1, len(per)), 4), "successes": succ,
           "seeds": seeds, "per_episode": per, "condition": a.condition, "data": a.data,
           "date": datetime.date.today().isoformat(), "task_config": a.task_config,
           "errors": sum(1 for r in per if "error" in r),
           "steps_dir": steps_dir,
           "n_action_steps": ((a.n_action_steps or 6) if a.arch == "dp" else (f"pi0_step {a.n_action_steps}" if a.n_action_steps else "pi0_step 50 (deploy_policy.yml)"))}
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(res, f, indent=1)
    print(f"{a.task} {a.arch} {a.split}: {succ}/{len(per)} = {res['success']:.3f} -> {out_path}")


if __name__ == "__main__":
    main()
