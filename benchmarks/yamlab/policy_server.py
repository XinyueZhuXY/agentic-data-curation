"""Batched LeRobot policy behind a stdin/stdout pipe, for eval.py (SimScale's Isaac env and LeRobot 0.4.4 live in
separate interpreters).

    LEROBOT_PYTHON policy_server.py CKPT [--device cuda] [--n-action-steps K]      (PYTHONPATH = release root)

Protocol: 8-byte little-endian length + .npz payload, no pickles. reset: seed (seeds torch for the DDPM noise of this
batch of episodes); act: one array per camera key (B,H,W,3) uint8 and state (B,D) float32 -> action (B,A) float32.
The B episodes run in lockstep (reset together), so the policy's observation/action queues hold batched tensors as
LeRobot's own batched evaluation does. Pre/post processors are those of policies.lerobot.policy.LeRobotPolicy.
"""
from __future__ import annotations

import io
import struct
import sys
from pathlib import Path

import numpy as np

sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent]


def read_msg(f):
    head = f.read(8)
    if len(head) < 8:
        return None
    (n,) = struct.unpack("<Q", head)
    return dict(np.load(io.BytesIO(f.read(n)), allow_pickle=False))


def write_msg(f, **arrays):
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    b = buf.getvalue()
    f.write(struct.pack("<Q", len(b)) + b)
    f.flush()


def main() -> None:
    import argparse

    import torch

    p = argparse.ArgumentParser()
    p.add_argument("ckpt")
    p.add_argument("--device", default="cuda")
    p.add_argument("--n-action-steps", type=int, default=0)
    a = p.parse_args()
    out, inp = sys.stdout.buffer, sys.stdin.buffer
    sys.stdout = sys.stderr
    from policies.lerobot.policy import LeRobotPolicy

    torch.set_num_threads(2)
    st = LeRobotPolicy(a.ckpt, device=a.device,
                        overrides={"n_action_steps": a.n_action_steps} if a.n_action_steps else None)
    write_msg(out, ok=np.array(1), cameras=np.array(st.camera_keys), state_dim=np.array(st.state_dim),
              model_dir=np.array(str(st.model_dir)))
    def prep(m):
        obs = {}
        for c in st.camera_keys:
            img = torch.from_numpy(np.ascontiguousarray(m[c])).permute(0, 3, 1, 2).float().div_(255.0)
            _, h, w = st.image_shapes[f"observation.images.{c}"]
            assert img.shape[-2:] == (h, w), (c, img.shape, (h, w))
            obs[f"observation.images.{c}"] = img
        obs["observation.state"] = torch.as_tensor(np.asarray(m["state"], dtype=np.float32))
        obs["task"] = [""] * obs["observation.state"].shape[0]
        return st.pre(obs)

    while True:
        m = read_msg(inp)
        if m is None or str(m["cmd"]) == "quit":
            break
        cmd = str(m["cmd"])
        if cmd == "reset":
            torch.manual_seed(int(m["seed"]))
            st.reset()
            write_msg(out, ok=np.array(1))
        elif cmd == "act":
            with torch.inference_mode():
                action = st.post(st.policy.select_action(prep(m)))
            write_msg(out, ok=np.array(1), action=action.float().cpu().numpy().astype(np.float32))
        else:
            write_msg(out, ok=np.array(0))


if __name__ == "__main__":
    main()
