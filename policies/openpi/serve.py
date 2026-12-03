"""Serve a RoboTwin pi0.5 checkpoint over openpi's websocket protocol, building the policy as RoboTwin's
policy/pi05/pi_model.py PI0.__init__ does (create_trained_policy on the checkpoint, norm stats from <ckpt>/assets/).

  cd $OPENPI_ROOT && .venv/bin/python /path/to/policies/openpi/serve.py --config pi05_aloha_full_base \
      --ckpt-dir RUN/ckpt/step_40000 [--asset-id ID] --port 8765

Norm stats: <ckpt>/assets/<asset id>/norm_stats.json, the asset id being --asset-id, else the config's repo id if that
folder exists, else the only folder with a norm_stats.json under assets/. They are passed to create_trained_policy
explicitly (identical to its own lookup).
The client (benchmarks/robotwin/eval.py --arch pi05) sends the observation dict PI0.update_observation_window builds
(state, images cam_high / cam_left_wrist / cam_right_wrist as CHW uint8, prompt) and executes actions[:pi0_step] like
deploy_policy.eval.
"""
import argparse
import glob
import logging
import os

from openpi.policies import policy_config as _policy_config
from openpi.serving import websocket_policy_server
from openpi.training import checkpoints as _checkpoints
from openpi.training import config as _config


def asset_id_of(ckpt_dir: str, repo: str, given: str | None) -> str:
    if given:
        return given
    if os.path.isdir(os.path.join(ckpt_dir, "assets", repo)):
        return repo
    root = os.path.join(ckpt_dir, "assets")
    found = [os.path.relpath(os.path.dirname(p), root)
             for p in glob.glob(os.path.join(root, "**", "norm_stats.json"), recursive=True)]
    if len(found) != 1:
        raise SystemExit(f"cannot tell the asset id under {root}: {found}")
    return found[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--asset-id", default=None)
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, force=True)
    cfg = _config.get_config(a.config)
    aid = asset_id_of(a.ckpt_dir, cfg.data.repo_id, a.asset_id)
    norm_stats = _checkpoints.load_norm_stats(os.path.join(a.ckpt_dir, "assets"), aid)
    policy = _policy_config.create_trained_policy(cfg, a.ckpt_dir, norm_stats=norm_stats)
    print(f"loaded {a.config} from {a.ckpt_dir} (assets {aid}); serving on port {a.port}", flush=True)
    websocket_policy_server.WebsocketPolicyServer(policy=policy, host="127.0.0.1", port=a.port,
                                                  metadata={"config": a.config, "ckpt": a.ckpt_dir,
                                                            "asset_id": aid}).serve_forever()


if __name__ == "__main__":
    main()
