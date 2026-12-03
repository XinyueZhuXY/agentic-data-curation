#!/usr/bin/env python
"""Evaluate an ACT checkpoint on a RoboSimStudio task: one worker, a list of seeds (eval.py starts the workers).

Runs under the RoboSimStudio interpreter. The episode is the sim_adapters RoboSimStudio episode (same environment,
cameras, randomization and success check as the privileged code's runs); the policy gets
common.policy_inputs(env.get_observation()) with the policy sensor model every 20 Hz control step, and its 14-D
action is applied with apply_policy_action. The episode ends when the task's goal latches (success) or after
--horizon control steps. The policy runs under LEROBOT_PYTHON (benchmarks/vabar/policy_server.py, one server per
worker, on GPU POLICY_GPU); ACT_N_ACTION_STEPS sets the actions executed per predicted chunk (default 20).

    python -m benchmarks.robosimstudio.rollout --ckpt RUN_DIR|ckpt.pt --seeds 1,2 --out OUT [--task TASK] [--horizon H]
        [--video-seeds 1,2] [--record-seeds 1,2] [--lowdim] [--rows FILE]

Writes OUT/episode_results.jsonl (resumable), OUT/videos/seed_<seed>.mp4 (zed_left|left_wrist|right_wrist, 10 fps),
OUT/records/seed_<seed>.npz (--record-seeds / --lowdim).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import traceback
import uuid
from multiprocessing.connection import Client
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmarks.robosimstudio import common as C  # noqa: E402
from benchmarks.robosimstudio import frames as F  # noqa: E402


class Server:
    def __init__(self, ckpt: str, log: Path):
        py = os.environ.get("LEROBOT_PYTHON") or sys.executable
        srv = str(REPO / "benchmarks" / "vabar" / "policy_server.py")
        self.sock = os.path.join(tempfile.gettempdir(), f"rss_policy_{os.getpid()}_{uuid.uuid4().hex[:6]}.sock")
        env = dict(os.environ)
        for k in ("PYTHONPATH", "VIRTUAL_ENV", "PYTHONHOME"):
            env.pop(k, None)
        env["CUDA_VISIBLE_DEVICES"] = os.environ.get("POLICY_GPU", "0")   # the simulator itself runs on the CPU
        self.proc = subprocess.Popen([py, srv, "--ckpt", ckpt, "--socket", self.sock, "--device", "cuda"],
                                     stdout=open(log, "w"), stderr=subprocess.STDOUT, env=env)
        deadline = time.time() + 900
        while True:
            try:
                self.conn = Client(self.sock, family="AF_UNIX", authkey=b"vabar-policy")
                break
            except (FileNotFoundError, ConnectionRefusedError):
                if self.proc.poll() is not None or time.time() > deadline:
                    raise RuntimeError(f"policy server failed to start (see {log})")
                time.sleep(1.0)
        self.conn.send(("info",))
        self.info = self.conn.recv()
        want = sorted(self.info["cameras"])
        if want != sorted(C.CAMERAS):
            raise RuntimeError(f"checkpoint cameras {want} != {sorted(C.CAMERAS)}")
        # the image sizes the checkpoint was trained on (RUN_DIR/policy.json image_hw) must be the task's
        trained = self.info.get("image_hw")
        if trained:
            trained = {c.removesuffix("_rgb"): tuple(v) for c, v in trained.items()}
            if trained != {c: C.hw(c) for c in C.CAMERAS}:
                raise RuntimeError(f"checkpoint image sizes {trained} != the task's {C.IMAGE_HW}")

    def call(self, *msg):
        self.conn.send(msg)
        return self.conn.recv()

    def close(self):
        try:
            self.call("close")
        except Exception:  # noqa: BLE001
            pass
        self.proc.wait(timeout=60)


SCENE_GEOMETRY = {   # the drawn geometry stored after the object poses: (reset info "draws" key, geometry keys)
    "tape_in_drawer": ("tape_draws", ("od", "id", "height", "box_length", "box_width", "box_height", "opening")),
    "insert_plate": ("insert_draws", None),   # None: every scalar of the drawn geometry, in sorted key order
}
SUCCESS = {
    "tape_in_drawer": "tape flat inside the top drawer, drawer < 4 mm open, both at rest for 0.5 s",
    "insert_plate": "cork plate standing in the dish rack (within 35 deg of vertical, across the rails, rim within "
                    "30 mm of the rail tops, touching the rack and neither the boxes nor a hand), at rest for 0.5 s",
}


def geometry_keys(info: dict) -> tuple[str, list[str]]:
    name, keys = SCENE_GEOMETRY[C.TASK]
    geo = ((info.get("draws") or {}).get(name) or {}).get("geometry") or {}
    if keys is None:
        keys = sorted(k for k, v in geo.items() if isinstance(v, (int, float)) and not isinstance(v, bool))
    return name, list(keys)


def scene_vector(info: dict) -> np.ndarray:
    """A scene's initial state: the world poses of the task's three objects after reset (7 each, xyz + xyzw) and the
    drawn geometry (SCENE_GEOMETRY)."""
    objs = info.get("objects_start") or {}
    name, keys = geometry_keys(info)
    geo = ((info.get("draws") or {}).get(name) or {}).get("geometry") or {}
    poses = [np.asarray(objs.get(n, np.zeros(7)), np.float64)[:7] for n in C.OBJECTS]
    return np.concatenate(poses + [np.array([float(geo.get(k, 0.0)) for k in keys])])


def export_scenes(rt, task_file: str, seeds: list[int], out: str) -> None:
    """The held-out scene file of these seeds: reset each scene and store scene_vector (no policy needed)."""
    from benchmarks import scenes as S
    import importlib.metadata

    episode = rt.Episode(rt._load_task(task_file), C.EVAL_HORIZON, profile="vision", render=False)
    inner = episode.env.env          # scenes are stored without camera frames, so the export needs no renderer
    inner.renderer = inner.obs_renderer = None
    inner.renderer_name = inner.obs_renderer_name = None      # a reset that rebuilds the scene builds none either
    rows, keys = [], []
    for s in seeds:
        info = episode.reset(s)
        keys = geometry_keys(info)[1]
        rows.append(scene_vector(info))
    episode.close()
    package = C.RSS_TASK.split("/")[0]
    meta = {"setting": C.SETTING, "benchmark": "robosimstudio", "task": C.RSS_TASK,
            "split": "heldout", "n": len(seeds), "seeds": f"{seeds[0]:,}-{seeds[-1]:,}",
            "horizon": C.EVAL_HORIZON, "control_hz": 20,
            "success": f"the task's goal ({C.TASK_ROOT.name}/{package}/nominal_dr.task): {SUCCESS[C.TASK]}; latched within the horizon",
            "actions_per_chunk": ACTIONS_PER_CHUNK.get(C.TASK, 20),
            "reset": f"RoboSimStudio Env.reset(seed) of {C.RSS_TASK} (the seed draws the whole scene: geometry, poses, "
                     "appearance, cameras, arm start)",
            "policy_sensor_model": C.SENSORS_SHA256,
            "policy_image_hw": {c: list(C.hw(c)) for c in C.CAMERAS},
            "versions": {k: importlib.metadata.version(k) for k in ("robosimstudio", "newton", "mujoco", "warp-lang")},
            "arrays": {"scene": f"float64 [N, {21 + len(keys)}]: {', '.join(C.OBJECTS)} world poses after reset (x y z "
                                f"qx qy qz qw each), then the drawn geometry {', '.join(keys)} (m, rad)"}}
    p = S.save(out, seeds, meta, scene=np.stack(rows))
    print(f"wrote {len(seeds)} scenes -> {p}")


ACTIONS_PER_CHUNK = {"insert_plate": 40}   # the final policy's actions per chunk where it is not 20


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", default=None, help="task name or task file (default: the selected task)")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--scenes", default="", help="held-out scene file: compare each reset with the stored scene")
    ap.add_argument("--export-scenes", default="", help="write the scenes of --seeds to this file (no policy)")
    ap.add_argument("--horizon", type=int, default=None, help="default: the task's evaluation horizon")
    ap.add_argument("--video-seeds", default="")
    ap.add_argument("--worker", default="0")
    ap.add_argument("--record-seeds", default="", help="save these episodes' frames/state/actions/objects (npz)")
    ap.add_argument("--lowdim", action="store_true", help="save every episode's state/actions/objects (npz, no frames; "
                    "development evaluations, for the failure analysis)")
    ap.add_argument("--rows", default="", help="also append each result row here (progress file)")
    a = ap.parse_args()
    a.task = str(C.task_file(C.select(a.task or C.TASK)))
    a.horizon = a.horizon or C.EVAL_HORIZON
    from sim_adapters.backends.rss import runtime as rt
    from sim_adapters.backends.rss.episode import HorizonExhausted

    if a.export_scenes:
        export_scenes(rt, a.task, [int(s) for s in a.seeds.split(",") if s.strip()], a.export_scenes)
        return
    if not a.ckpt or a.out is None:
        sys.exit("--ckpt and --out are required")
    ref = {}
    if a.scenes:
        from benchmarks import scenes as S
        z = S.load(a.scenes)
        ref = {int(sd): z["scene"][i] for i, sd in enumerate(z["seeds"])}

    a.out.mkdir(parents=True, exist_ok=True)
    rows_path = a.out / "episode_results.jsonl"
    done = set()
    if rows_path.exists():
        done = {json.loads(l)["seed"] for l in rows_path.read_text().splitlines() if l.strip()}
    seeds = [int(s) for s in a.seeds.split(",") if s.strip() and int(s) not in done]
    if not seeds:
        return
    video_seeds = {int(s) for s in a.video_seeds.split(",") if s.strip()}
    record_seeds = {int(s) for s in a.record_seeds.split(",") if s.strip()}
    task = rt._load_task(a.task)
    episode = rt.Episode(task, a.horizon, profile="vision", render=True)
    server = Server(a.ckpt, a.out / f"server_{a.worker}.log")
    for seed in seeds:
        t0 = time.time()
        row: dict = {"seed": seed, "ckpt": a.ckpt, "n_action_steps": os.environ.get("ACT_N_ACTION_STEPS", "20")}
        frames = [] if seed in video_seeds else None
        sensors = None
        frames_rec = seed in record_seeds
        rec = ({k: [] for k in ((*C.IMAGE_KEYS,) if frames_rec else ()) + ("state", "actions", "objects", "step")}
               if frames_rec or a.lowdim else None)
        try:
            env = episode.env
            info = episode.reset(seed)
            if seed in ref:
                row["scene_match"] = bool(np.allclose(scene_vector(info), ref[seed], atol=1e-4))
            server.call("reset")
            sensors = C.student_sensors(seed) if C.sensors_on() else None
            row["sensor_model"] = C.SENSORS_SHA256 if sensors is not None else "off"
            close = "horizon"
            n_act = int(os.environ.get("ACT_N_ACTION_STEPS", "20"))
            lazy = frames is None and not frames_rec and F.usable(env, n_act)   # a low-dim record needs no frames
            need = F.needed_fixed(F.source_table(C.student_sensors if sensors is not None else None, seed, a.horizon),
                                   a.horizon, n_act) if lazy else None
            row["lazy_render"] = bool(lazy)
            for _ in range(a.horizon):
                g = int(env._sim_step_count)
                if lazy:
                    obs = F.observe(env, need.get(g, ()))
                    images, state = F.policy_inputs(obs, C.resize)
                else:
                    obs = env.get_observation()
                    images, state = C.policy_inputs(obs)
                if sensors is not None:     # the policy sensor model, indexed by control step (0 = reset)
                    policy = sensors.observe(state, images, g)
                    images, state = policy["images"], np.asarray(policy["state"], np.float32)
                if lazy:
                    if g % n_act == 0:      # a query step: every camera's frame must be a rendered one
                        missing = [c for c in C.CAMERAS if images[c] is None]
                        if missing:
                            raise RuntimeError(f"step {g}: a policy query has no frame for {missing}")
                    else:                   # between queries the policy pops its open-loop chunk and reads no image
                        images = {}
                if frames is not None and env._sim_step_count % 2 == 0:
                    frames.append(C.tile(images))
                action = np.asarray(server.call("act", images, state, ""), dtype=np.float64)
                if rec is not None:
                    if frames_rec:
                        for c in C.CAMERAS:
                            rec[f"{c}_rgb"].append(images[c])
                    rec["state"].append(state)
                    rec["actions"].append(action.astype(np.float32))
                    objs = env.last_obs.get("objects") or {}
                    rec["objects"].append(np.concatenate([np.asarray(objs.get(n, np.zeros(7)), np.float32)[:7]
                                                          for n in C.OBJECTS]))
                    rec["step"].append(int(env._sim_step_count))
                try:
                    env.apply_policy_action(action)
                except HorizonExhausted:
                    break
                if env.task_completed():
                    close = "success"
                    break
            row.update(success=env.task_completed(), episode_length=env._sim_step_count, termination_reason=close,
                       metrics=rt._metrics(env, info))
        except Exception as exc:  # noqa: BLE001
            row.update(success=False, episode_length=0, termination_reason="runner_error",
                       error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc()[-2000:])
        if sensors is not None:
            (a.out / "sensor_draws").mkdir(exist_ok=True)
            sensors.write_log(str(a.out / "sensor_draws" / f"seed_{seed}.json"))
        if rec is not None and rec["state"]:
            (a.out / "records").mkdir(exist_ok=True)
            tmp = a.out / "records" / f".seed_{seed}.npz.tmp"      # atomic: eval.py merges only complete files
            with open(tmp, "wb") as fh:
                np.savez(fh, success=bool(row.get("success")), seed=seed, frames=frames_rec,
                         **{k: np.stack(v) if k.endswith("_rgb") else np.asarray(v) for k, v in rec.items()})
            os.replace(tmp, a.out / "records" / f"seed_{seed}.npz")
        if frames:
            import imageio.v2 as imageio
            (a.out / "videos").mkdir(exist_ok=True)
            imageio.mimsave(a.out / "videos" / f"seed_{seed}.mp4", frames, fps=10, macro_block_size=1)
        row["wall_s"] = round(time.time() - t0, 2)
        for path in [rows_path] + ([Path(a.rows)] if a.rows else []):
            with path.open("a") as fh:
                fh.write(json.dumps(row, default=float) + "\n")
        print(f"seed {seed} success={row.get('success')} len={row.get('episode_length')} {row['wall_s']}s", flush=True)
    server.close()
    episode.close()


if __name__ == "__main__":
    main()
