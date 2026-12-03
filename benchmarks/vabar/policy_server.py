"""Serve one policy checkpoint (ACT, or LeRobot) to one VABAR eval worker over a Unix socket.

    LEROBOT_PYTHON policy_server.py --ckpt RUN_DIR|checkpoint --socket PATH [--device cuda]

Requests (multiprocessing.connection, pickled tuples):
  ("reset",)                                  -> "ok"
  ("act", {cam: HxWx3 uint8}, state(14,), task) -> action (14,) float32
  ("info",)                                   -> {"cameras": [...], "state_dim": n, "model_dir": ...}
  ("close",)                                  -> exits
"""

from __future__ import annotations

import argparse
import os
import sys
from multiprocessing.connection import Listener
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))


class ActCPolicy:
    """An ACT checkpoint (policies/act/train_image_act.py) through policies/act/image_act_policy.py: image
    scaling and ImageNet normalisation, proprio/action normalisation from the checkpoint's norm_stats.json,
    ACT_N_ACTION_STEPS (default 20) actions executed open-loop from each predicted chunk. The checkpoint must be
    trained with student_env=yam: no image flip, no action clip (absolute joint radians)."""

    def __init__(self, ckpt: str, device: str):
        p = Path(ckpt).expanduser()
        if p.is_dir():
            p = p / "checkpoints" / "last.pt"
        p = p.resolve()  # last.pt is a symlink; norm_stats.json sits next to the real file
        os.environ.update(POLICY_CKPT=str(p), POLICY_DEVICE=device)
        from policies.act.image_act_policy import Policy

        self.p = Policy()
        self.model_dir = p
        if self.p.flip or self.p.clip != float("inf"):
            raise SystemExit(f"{p}: trained without student_env=yam")
        self.camera_keys = [k.removesuffix("_rgb") for k in self.p.image_keys]
        self.state_dim = len(self.p.prop_mean)
        # the per-camera image sizes it was trained on (policies/act/train.py records them in RUN_DIR/policy.json)
        import json
        meta = p.parent.parent / "policy.json"
        self.image_hw = (json.loads(meta.read_text()).get("image_hw") if meta.is_file() else None) or None

    def reset(self) -> None:
        self.p.reset()

    def act(self, images, state, task=""):
        obs = {f"{k}_rgb": v for k, v in images.items()}
        obs[self.p.prop_keys[0]] = state
        return self.p.act(obs, {}).astype("float32")


def load_policy(ckpt: str, device: str):
    p = Path(ckpt).expanduser()
    if p.suffix == ".pt" or (p / "checkpoints" / "last.pt").exists():
        return ActCPolicy(ckpt, device)
    from policies.lerobot.policy import LeRobotPolicy

    return LeRobotPolicy(ckpt, device=device)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--socket", required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    policy = load_policy(args.ckpt, args.device)
    if os.path.exists(args.socket):
        os.unlink(args.socket)
    with Listener(args.socket, family="AF_UNIX", authkey=b"vabar-policy") as listener:
        print(f"[policy_server] ready {policy.model_dir}", flush=True)
        with listener.accept() as conn:
            while True:
                try:
                    msg = conn.recv()
                except EOFError:
                    break
                kind = msg[0]
                if kind == "reset":
                    policy.reset()
                    conn.send("ok")
                elif kind == "act":
                    _, images, state, task = msg
                    conn.send(policy.act(images, state, task))
                elif kind == "info":
                    conn.send({"cameras": policy.camera_keys, "state_dim": policy.state_dim,
                               "model_dir": str(policy.model_dir), "image_hw": getattr(policy, "image_hw", None)})
                elif kind == "close":
                    conn.send("ok")
                    break


if __name__ == "__main__":
    main()
