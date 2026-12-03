"""ACT policy server for benchmarks/maniskill/eval.py (one process per rollout worker).

    python act_server.py CKPT.pt        (stdin/stdout: length-prefixed npz messages)

Loads the checkpoint with policies/act/image_act_policy.Policy (ImageNet normalisation, per-key proprio/action
statistics, ACT_N_ACTION_STEPS actions of each chunk executed open loop, default 20). Messages: reset (seed: torch and
numpy seeded, the action queue cleared); act with state (25-D = qpos|qvel|tcp_pose) and one HxWx3 uint8 image per
camera -> action (7-D float32); quit.
"""
from __future__ import annotations

import io
import os
import struct
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]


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


def main():
    ckpt = sys.argv[1]
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    os.environ["POLICY_CKPT"] = os.path.realpath(ckpt)   # checkpoints/last.pt -> train/model_epoch_E.pt (norm_stats.json beside it)
    os.environ.setdefault("POLICY_DEVICE", "cuda")
    out = sys.stdout.buffer
    sys.stdout = sys.stderr   # keep the pipe clean
    import torch
    from policies.act.image_act_policy import Policy
    pol = Policy()
    assert not pol.flip, "ManiSkill checkpoints are trained with student_env=yam (no image flip)"
    keys = list(pol.prop_keys)
    assert keys == ["qpos", "qvel", "tcp_pose"], keys
    cams = [k[: -len("_image")] for k in pol.image_keys]
    write_msg(out, ok=np.array(1), cameras=np.array(cams), state_dim=np.array(25),
              n_action_steps=np.array(pol.n_action_steps))
    inp = sys.stdin.buffer
    while True:
        m = read_msg(inp)
        if m is None:
            break
        cmd = str(m["cmd"])
        if cmd == "quit":
            write_msg(out, ok=np.array(1))
            break
        if cmd == "reset":
            seed = int(m.get("seed", 0))
            torch.manual_seed(seed)
            np.random.seed(seed % (2 ** 32))
            pol.reset()
            write_msg(out, ok=np.array(1))
        elif cmd == "act":
            st = np.asarray(m["state"], np.float32)
            obs = {"qpos": st[:9], "qvel": st[9:18], "tcp_pose": st[18:25]}
            for c in cams:
                obs[c + "_image"] = m[c]
            a = pol.act(obs, {})
            write_msg(out, ok=np.array(1), action=np.asarray(a, np.float32))
        else:
            write_msg(out, ok=np.array(0))


if __name__ == "__main__":
    main()
