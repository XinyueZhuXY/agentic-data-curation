"""Render policy observations offline from a recorded fleet run: ``--solve render_offline:Render``.

RoboSimStudio's fleet recorder (``vabar run --record``) writes per episode ``<run>/<episode dir>/steps.npz``
(action = joint_position targets + gripper command, joint_q, step, success; one row per control step) and
``privileged.npz`` (body_q). For each recorded episode this solution resets the single-world env to the same
episode, then for every frame step t = 0, EVERY, 2*EVERY, ... <= T writes the recorded joint_q/body_q of step t into
the env state and renders the policy's camera rig (vabar_common.PolicyRig: a fresh renderer, the same frame
sequence a live policy sees), and reads proprio through the env's own embodiment observer. Step 0 is the live reset state.
Writes one npz per episode (``targets`` indexed by control step, ``state_frames``, ``frame_steps``, ``rgb_<cam>``), then
ends the episode (policy_request). Nothing is simulated.

Env: TAPE_RUN (the collect run directory), RECORD_DIR (output directory).
Checks written into meta: body/joint layout sizes match, and the reset state vs the tape's first row.
"""

from __future__ import annotations

import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from robosimstudio_bench.solutions.base import SolutionBase

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vabar_common as C  # noqa: E402


def find_tape(run: Path, episode: int) -> Path:
    for meta in sorted(glob.glob(str(run / "**" / "meta.json"), recursive=True)):
        try:
            m = json.loads(Path(meta).read_text())
        except Exception:
            continue
        ep = m.get("episode_id", m.get("episode", (m.get("episode_meta") or {}).get("episode_id")))
        if ep is not None and int(ep) == episode and (Path(meta).parent / "steps.npz").is_file():
            return Path(meta).parent
    raise FileNotFoundError(f"no recorded episode {episode} under {run}")


class Render(SolutionBase):
    def __init__(self, env, **kwargs):
        super().__init__(env, **kwargs)
        self.run = Path(os.environ["TAPE_RUN"])
        self.out = Path(os.environ["RECORD_DIR"])
        self.out.mkdir(parents=True, exist_ok=True)
        self.rig = C.PolicyRig()

    def configure_runtime(self, *, clock="free", obs_render="per-step"):
        if obs_render == "on-demand":  # as SolutionGraph does: the env must not render its own rig every step
            self.env.obs_render_enabled = False

    def reset(self, obs, info):
        env = self.env
        ep = int(info["episode_id"])
        t0 = time.time()
        tape = find_tape(self.run, ep)
        meta = json.loads((tape / "meta.json").read_text())
        steps = np.load(tape / "steps.npz")
        priv = np.load(tape / "privileged.npz")
        action, joint_q, step = steps["action"], steps["joint_q"], steps["step"].astype(int)
        body_q = priv["body_q"]
        T = int(step[-1])
        checks = {"rows": int(len(step)), "first_step": int(step[0]), "last_step": T,
                  "contiguous": bool(np.all(np.diff(step) == 1)),
                  "body_q_shape": list(body_q.shape[1:]), "env_body_q_shape": list(env.state.body_q.shape),
                  "joint_q_len": int(joint_q.shape[1]), "env_joint_q_len": int(env.state.joint_q.shape[0])}
        if checks["joint_q_len"] != checks["env_joint_q_len"] or step[0] != 1 or not checks["contiguous"]:
            raise RuntimeError(f"layout mismatch for episode {ep}: {checks}")
        row = {int(s): i for i, s in enumerate(step)}
        reset_q = np.asarray(env.state.joint_q.numpy(), dtype=np.float32)
        reset_b = np.asarray(env.state.body_q.numpy(), dtype=np.float32)
        # Bodies by pose: a fleet wave's model adds bodies the single-world model holds as static shapes (the welded
        # pegboard and hooks, posed per world), so its body rows are a superset. Each single-world body is the tape
        # row nearest it after the first step (unique, < 1 cm); the rows left over must never move.
        dist = np.linalg.norm(body_q[0][None, :, :3] - reset_b[:, None, :3], axis=2)
        body_map = dist.argmin(axis=1)
        matched = dist[np.arange(len(body_map)), body_map]
        extra = sorted(set(range(body_q.shape[1])) - set(body_map.tolist()))
        checks.update({"body_map": body_map.tolist(), "body_match_max_mm": round(float(matched.max()) * 1000, 3),
                       "extra_rows": extra,
                       "extra_rows_motion_max_m": float(np.abs(body_q[:, extra, :3] - body_q[:1, extra, :3]).max())
                       if extra else 0.0,
                       "reset_vs_step1_joint_q_maxabs": float(np.abs(reset_q - joint_q[0]).max())})
        if len(set(body_map.tolist())) != len(body_map) or matched.max() > 0.01 or checks["extra_rows_motion_max_m"] > 1e-4:
            raise RuntimeError(f"body mapping failed for episode {ep}: {checks}")
        targets0 = C.target_action(env)
        self.rig.reset(env)
        frame_steps, state_frames, rgb = [], [], {c: [] for c in C.CAMERAS}
        for t in range(0, T + 1, C.EVERY):
            if t > 0:
                i = row.get(t)
                if i is None:
                    raise RuntimeError(f"episode {ep}: no tape row for step {t}")
                env.state.joint_q.assign(joint_q[i].astype(env.state.joint_q.numpy().dtype))
                env.state.body_q.assign(body_q[i][body_map].astype(np.float32))
            frames = self.rig.render(env)
            for c in C.CAMERAS:
                rgb[c].append(frames[c])
            state_frames.append(C.state_vector(env._observe_proprio()))
            frame_steps.append(t)
        targets = np.zeros((T + 1, action.shape[1]), dtype=np.float32)
        targets[0] = targets0
        for s, i in row.items():
            targets[s] = action[i]
        success = bool(meta.get("success"))  # the episode row's verdict (the per-row flag is not final)
        m = {"episode": ep, "success": success, "close_kind": str(meta.get("close_kind", "")), "steps": T,
             "reward": float(meta.get("reward", 0.0) or 0.0), "every": C.EVERY, "source": str(tape),
             "checks": checks, "wall_s": round(time.time() - t0, 1)}
        arrays = {"targets": targets, "state_frames": np.stack(state_frames), "frame_steps": np.asarray(frame_steps)}
        for c in C.CAMERAS:
            arrays[f"rgb_{c}"] = np.stack(rgb[c])
        path = self.out / f"ep{ep:07d}_offline.npz"
        np.savez_compressed(path.with_suffix(".tmp.npz"), meta=json.dumps(m), **arrays)
        os.replace(path.with_suffix(".tmp.npz"), path)
        print(f"[render_offline] {path.name} {json.dumps(m)}", flush=True)
        self.rig.close()
        env.request_termination("rendered offline")

    def get_action(self, obs):
        del obs
        return self.env.idle_action()
