#!/usr/bin/env python
"""Evaluate a LeRobot Diffusion Policy checkpoint on SimScale PutPotOnCooktop over seeded scenes.

    python -m benchmarks.yamlab.eval --task put_pot_on_cooktop --arch dp --ckpt RUN_DIR|CHECKPOINT --split heldout|dev
        --n N [--start 0] [--record K] [--workers W] [--n-action-steps K] --out RESULT.json

Scenes yam_env.scene_draws(seed) run in lockstep waves of 25 parallel envs (one Isaac Lab process per worker, GPU
PhysX, SimScale's evaluation mode, asset pot_033 + cooktop_033, grasp clamp on, no domain randomization). Each wave:
set_scenes -> env.reset() -> yam_env.refresh_cameras (so the first observation shows the new scene) -> the policy
(policy_server.py under LEROBOT_PYTHON, batched, DDPM noise seeded with the wave's first seed) acts every control step
until every env of the wave has terminated or timed out (5400 steps = 180 s); success = the env's info["success"] on
the step its episode ended. A wave shorter than 25 is padded with its last seed. Worker processes run under
YAMLAB_PYTHON (SimScale's Isaac Sim interpreter; default: this interpreter), ~12 GB of GPU memory each.

Scenes (25 seeds per wave, from --start):
  heldout = 200 scenes, seeds 160,900,000 + start + i (--start a multiple of 25, start + n <= 200).
  dev  = seeds 160,400,000 + start + i; seeds inside the reserved blocks (160,000,000-160,299,999 privileged-code
         development, 160,900,000-160,999,999 held-out) are refused.
--n-action-steps K: actions executed per predicted chunk (1..15; default the checkpoint's, 8).
Records (dev split only; the held-out split records nothing): every episode's low-dimensional record is kept for the
failure analysis (`fx failure-analysis` works on any dev eval, automatic ones included); --record K additionally keeps the
camera frames of the first K scenes (in seed order): <out dir>/rollouts/shard_<w>.hdf5 (written as
.shard_<w>.hdf5.part while the worker runs, renamed when it ends, so a reader never sees a partial shard), group
ep_<seed>: states [T+1,30] (simulator state before each of the T actions, then the state on the terminating step
before the env's auto-reset: pot pose, cooktop pose (7 each: position + quaternion wxyz, env frame), left arm 6 joints
+ 2 finger joints, right arm 6 + 2; gzip), actions [T,14] (gzip), obs/<camera> [T] (only the first K: JPEG bytes as
variable-length uint8, quality 90; ~90 MB for a failed 5,400-step episode), attrs seed, success, steps, pick.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
TEST_BASE, HELDOUT_N, DEV_BASE, WAVE = 160_900_000, 200, 160_400_000, 25
RESERVED = [(160_000_000, 160_300_000), (160_900_000, 161_000_000)]
HORIZON = 5400
LEROBOT_PY = os.environ.get("LEROBOT_PYTHON", sys.executable)
YAMLAB_PY = os.environ.get("YAMLAB_PYTHON", sys.executable)


# ---------------------------------------------------------------- policy server client
class Server:
    def __init__(self, ckpt, gpu, extra=()):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONPATH=str(REPO), OMP_NUM_THREADS="2",
                   MKL_NUM_THREADS="2")
        for k in ("PYTHONHOME", "VIRTUAL_ENV", "CONDA_PREFIX", "LD_LIBRARY_PATH", "LD_PRELOAD", "PYTHONNOUSERSITE"):
            env.pop(k, None)
        self.p = subprocess.Popen([LEROBOT_PY, str(HERE / "policy_server.py"), str(ckpt), *extra],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env, cwd=str(REPO))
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

    def close(self):
        try:
            self.call(cmd=np.array("quit"))
        except Exception:
            pass
        self.p.wait(timeout=30)


def batched_state(env) -> np.ndarray:
    o = env.scene.env_origins
    parts = []
    for name in ("pot", "cooktop"):
        rs = env.scene[name].data.root_state_w[:, :7].clone()
        rs[:, :3] -= o
        parts.append(rs)
    for a in ("left", "right"):
        parts.append(env.scene[f"{a}_arm"].data.joint_pos[:, :8])
    import torch
    return torch.cat(parts, 1).double().cpu().numpy()


def jpeg(img: np.ndarray) -> np.ndarray:
    import cv2
    ok, buf = cv2.imencode(".jpg", np.ascontiguousarray(img[:, :, ::-1]), [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    return np.frombuffer(buf.tobytes(), np.uint8)


def _bool(x):
    return np.asarray(x.detach().cpu().numpy() if hasattr(x, "detach") else x).astype(bool).reshape(-1)


# ---------------------------------------------------------------- worker (one Isaac Lab process, waves of 25 envs)
def worker(cfg: dict) -> None:
    sys.path.insert(0, str(HERE))
    from yam_env import launch_app
    app = launch_app(device="cuda:0")
    try:
        run_waves(cfg)
    except BaseException:  # noqa: BLE001
        import traceback
        traceback.print_exc()   # SimulationApp.close() ends the process before Python would print it
        sys.stdout.flush(); sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush()
    os._exit(0)                 # Isaac Sim's shutdown can hang; every result is on disk
    app.close()


def run_waves(cfg: dict) -> None:
    import h5py
    import torch
    from yam_env import make_env, refresh_cameras, set_scenes, policy_obs
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    env = make_env(num_envs=WAVE, device="cuda:0")
    nas = int(cfg.get("n_action_steps") or 0)
    server = Server(cfg["ckpt"], gpu, ["--n-action-steps", str(nas)] if nas else [])
    cams = [str(c) for c in server.info["cameras"]]
    out = Path(cfg["part"])
    per = json.loads(out.read_text())["per_seed"] if out.exists() else {}
    per = {int(k): v for k, v in per.items()}
    rec_seeds = set(cfg.get("record_seeds") or [])
    frame_seeds = set(cfg.get("frame_seeds") or [])
    shard = Path(cfg["shard"]) if rec_seeds else None
    pre: dict[int, np.ndarray] = {}
    reset0 = env._reset_idx
    watch = {"on": False}

    def reset_idx(env_ids, *a, **k):   # the state on the terminating step, before the auto-reset (read-only)
        if watch["on"]:
            st = batched_state(env)
            for i in (env_ids.tolist() if hasattr(env_ids, "tolist") else list(env_ids)):
                pre.setdefault(int(i), st[int(i)])
        return reset0(env_ids, *a, **k)
    env._reset_idx = reset_idx
    t0 = time.time()
    for wave in cfg["waves"]:
        if all(s in per for s in wave):
            continue
        padded = wave + [wave[-1]] * (WAVE - len(wave))
        set_scenes(env, padded)
        watch["on"] = False
        env.reset()
        obs = refresh_cameras(env)      # the cameras still show the previous wave's last frame after reset
        pre.clear()
        watch["on"] = True
        server.call(cmd=np.array("reset"), seed=np.array(wave[0], dtype=np.int64))
        n = WAVE
        done = np.zeros(n, bool); succ = np.zeros(n, bool); steps = np.zeros(n, int); pick = np.zeros(n, bool)
        recs = {i: {"states": [], "actions": [], "frames": {c: [] for c in cams}}
                for i, s in enumerate(wave) if s in rec_seeds}
        tw = time.time()
        for t in range(HORIZON):
            images, state = policy_obs(obs)
            if recs:
                st = batched_state(env)
                for i, r in recs.items():
                    if not done[i]:
                        r["states"].append(st[i])
                        for c in (cams if wave[i] in frame_seeds else ()):
                            r["frames"][c].append(jpeg(images[c][i]))
            act = server.call(cmd=np.array("act"), state=state, **{c: images[c] for c in cams})["action"]
            for i, r in recs.items():
                if not done[i]:
                    r["actions"].append(np.asarray(act[i], np.float32))
            obs, _, term, trunc, info = env.step(torch.as_tensor(act, device=env.device))
            ended = (_bool(term) | _bool(trunc)) & ~done
            succ[ended] = _bool(info["success"])[ended]
            pick[~done] |= _bool(info["stage1_success"])[~done]
            steps[ended] = t + 1
            done |= ended
            if done[:len(wave)].all():
                break
        steps[~done] = HORIZON
        watch["on"] = False
        for i, s in enumerate(wave):
            per[s] = {"success": bool(succ[i]), "steps": int(steps[i]), "pick": bool(pick[i] or succ[i])}
        if recs:
            st_now = batched_state(env)
            with h5py.File(shard, "a") as f:
                for i, r in recs.items():
                    s = wave[i]
                    if f"ep_{s}" in f:
                        del f[f"ep_{s}"]
                    g = f.create_group(f"ep_{s}")
                    last = pre.get(i, st_now[i] if not done[i] else r["states"][-1])
                    g.create_dataset("states", data=np.stack(r["states"] + [last]), compression="gzip", compression_opts=1)
                    g.create_dataset("actions", data=np.stack(r["actions"]), compression="gzip", compression_opts=1)
                    vlen = h5py.vlen_dtype(np.dtype("uint8"))
                    for c in (cams if s in frame_seeds else ()):
                        fr = r["frames"][c]
                        ds = g.create_dataset(f"obs/{c}", (len(fr),), dtype=vlen)
                        for k, x in enumerate(fr):
                            ds[k] = x
                    g.attrs.update(seed=int(s), success=bool(succ[i]), steps=int(steps[i]), pick=bool(pick[i] or succ[i]))
        k = sum(v["success"] for v in per.values())
        print(f"[eval] wave {wave[0]}..{wave[-1]}: {int(succ[:len(wave)].sum())}/{len(wave)} in {time.time() - tw:.0f}s "
              f"(worker total {k}/{len(per)}, {time.time() - t0:.0f}s)", flush=True)
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps({"per_seed": {str(s): v for s, v in sorted(per.items())}}))
        tmp.replace(out)
    server.close()


# ---------------------------------------------------------------- main process
def launch(cfg: dict, cf: Path, log: Path) -> subprocess.Popen:
    cf.write_text(json.dumps(cfg))
    env = dict(os.environ)
    for k in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV"):
        env.pop(k, None)
    return subprocess.Popen([YAMLAB_PY, "-I", str(Path(__file__).resolve()), "--worker", str(cf)],
                            stdout=open(log, "a"), stderr=subprocess.STDOUT, env=env, cwd=str(cf.parent))


def main() -> None:
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        worker(json.loads(Path(sys.argv[2]).read_text()))
        return
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", default="put_pot_on_cooktop")
    p.add_argument("--arch", default="dp")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--split",  # heldout = the held-out evaluation scenes
                   default="dev")
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--record", type=int, default=0, help="also keep the camera frames of the first K scenes")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--n-action-steps", type=int, default=0)
    p.add_argument("--out", required=True)
    p.add_argument("--condition", default="")
    p.add_argument("--data", default="")
    a = p.parse_args()
    if a.task != "put_pot_on_cooktop":
        raise SystemExit("this adapter evaluates put_pot_on_cooktop")
    if a.arch != "dp":
        raise SystemExit("this adapter evaluates LeRobot Diffusion Policy (dp) checkpoints")
    if a.n_action_steps and not 1 <= a.n_action_steps <= 15:
        raise SystemExit("--n-action-steps must be 1..15 (horizon 16, 2 observation steps)")
    if a.start < 0 or a.n < 1 or a.record < 0:
        raise SystemExit("--start >= 0, --n >= 1, --record >= 0")
    if a.split == "heldout":
        if a.start % WAVE or a.start + a.n > HELDOUT_N:
            raise SystemExit("the held-out split is 200 scenes in waves of 25: --start a multiple of 25, start + n <= 200")
        seeds = [TEST_BASE + a.start + i for i in range(a.n)]
    elif a.split == "dev":
        seeds = [DEV_BASE + a.start + i for i in range(a.n)]
        for lo, hi in RESERVED:
            if seeds[0] < hi and seeds[-1] >= lo:
                raise SystemExit("those development scenes are in a reserved block: choose another --start")
    else:
        raise SystemExit("--split heldout|dev")
    ckpt = str(Path(a.ckpt).resolve())
    out = Path(a.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    work = out.parent / f"{out.stem}_work"
    work.mkdir(exist_ok=True)
    rec_dir = out.parent / "rollouts"
    # every dev episode keeps its low-dimensional record (fx failure-analysis on any eval); --record K adds the frames of the first K
    record_seeds = list(seeds) if a.split == "dev" else []
    frame_seeds = record_seeds[:min(a.record, len(seeds))]
    if record_seeds:
        rec_dir.mkdir(exist_ok=True)
    waves = [seeds[k:k + WAVE] for k in range(0, len(seeds), WAVE)]
    W = max(1, min(a.workers, len(waves)))
    groups = [waves[i::W] for i in range(W)]
    t0 = time.time()
    procs = {}
    for w, g in enumerate(groups):
        mine = [s for wv in g for s in wv]
        cfg = {"ckpt": ckpt, "n_action_steps": a.n_action_steps, "waves": g, "part": str(work / f"part{w}.json"),
               "record_seeds": [s for s in record_seeds if s in mine], "frame_seeds": [s for s in frame_seeds if s in mine],
               "shard": str(rec_dir / f".shard_{w}.hdf5.part")}
        procs[w] = (launch(cfg, work / f"worker{w}.json", work / f"worker{w}.log"), cfg, 0)
        time.sleep(20)
    per: dict[int, dict] = {}
    while procs:
        time.sleep(15)
        for w, (pr, cfg, tries) in list(procs.items()):
            if pr.poll() is None:
                continue
            part = Path(cfg["part"])
            got = {int(k): v for k, v in json.loads(part.read_text())["per_seed"].items()} if part.exists() else {}
            missing = [s for wv in cfg["waves"] for s in wv if s not in got]
            if missing and tries < 1:     # a crashed Isaac process: rerun its unfinished waves once (resumes)
                print(f"worker {w} exited {pr.returncode} with {len(missing)} scenes left; rerunning", flush=True)
                procs[w] = (launch(cfg, work / f"worker{w}.json", work / f"worker{w}.log"), cfg, tries + 1)
                continue
            per.update(got)
            del procs[w]
            if Path(cfg["shard"]).exists():   # the finished worker's records become visible at once, whole
                os.replace(cfg["shard"], rec_dir / f"shard_{w}.hdf5")
            print(f"worker {w} finished (exit {pr.returncode}) {(time.time() - t0) / 60:.1f} min", flush=True)
    rows = [{"seed": s, **per[s]} for s in seeds if s in per]
    lost = [s for s in seeds if s not in per]
    if lost:
        raise SystemExit(f"{len(lost)} scenes without a result (see {work}/worker*.log)")
    k = sum(r["success"] for r in rows)
    n = len(rows)
    res = {"benchmark": "yamlab", "task": a.task, "arch": a.arch, "ckpt": ckpt, "split": a.split, "n": n,
           "successes": k, "success": k / n if n else 0.0, "pick_rate": sum(r["pick"] for r in rows) / n if n else 0.0,
           "seeds": seeds, "per_episode": rows, "condition": a.condition, "data": a.data,
           "n_action_steps": a.n_action_steps or None, "horizon": HORIZON, "wave": WAVE,
           "recorded": len(record_seeds), "recorded_frames": len(frame_seeds), "seconds": round(time.time() - t0)}
    out.write_text(json.dumps(res, indent=1))
    print(f"{a.split}: success {k}/{n} = {res['success']:.3f}  (pick {res['pick_rate']:.3f})", flush=True)


if __name__ == "__main__":
    main()
