#!/usr/bin/env python
"""Train the original ACT (tonyzhaozh/act @ 742c753, imitate_episodes.py, unmodified) on one sim_insertion data dir.

    train_official.py --data DIR --ckpt-dir OUT --seed 101 [--num-epochs 2000] [--act-repo ACT_DIR] [--task sim_insertion_human]

DIR holds episode_0.hdf5 .. episode_49.hdf5 in the ACT repo's layout (/action (T,14), /observations/qpos (T,14),
/observations/qvel, /observations/images/top (T,480,640,3) uint8, attr sim=True; every episode the same T).
The only thing this wrapper changes is SIM_TASK_CONFIGS[task]['dataset_dir'] (the repo's DATA_DIR placeholder);
the command line is the README's training command (ACT, kl 10, chunk 100, hidden 512, batch 8, ff 3200, lr 1e-5,
2000 epochs). The repo itself fixes enc 4 / dec 7 layers, 8 heads, resnet18, lr_backbone 1e-5, 80/20 train/val split
(split seed set_seed(1)), and writes policy_best.ckpt (lowest val loss), policy_last.ckpt and every 100th epoch.
"""
import argparse
import json
import os
import runpy
import sys
import time

p = argparse.ArgumentParser()
p.add_argument("--data", required=True)
p.add_argument("--ckpt-dir", required=True)
p.add_argument("--seed", type=int, required=True)
p.add_argument("--num-epochs", type=int, default=2000)
p.add_argument("--task", default="sim_insertion_human")
p.add_argument("--num-episodes", type=int, default=0, help="episodes in --data (default: count episode_*.hdf5)")
p.add_argument("--act-repo", default=os.environ.get("ALOHA_ACT_ROOT"), help="ACT repo checkout ($ALOHA_ACT_ROOT)")
a = p.parse_args()

repo = os.path.abspath(a.act_repo)
sys.path.insert(0, repo)
os.chdir(repo)
import constants  # noqa: E402

constants.SIM_TASK_CONFIGS[a.task]["dataset_dir"] = os.path.abspath(a.data)
n_eps = a.num_episodes or len([f for f in os.listdir(a.data) if f.startswith("episode_") and f.endswith(".hdf5")])
constants.SIM_TASK_CONFIGS[a.task]["num_episodes"] = n_eps   # the repo's 50 for the official data
os.makedirs(a.ckpt_dir, exist_ok=True)
argv = ["imitate_episodes.py", "--task_name", a.task, "--ckpt_dir", os.path.abspath(a.ckpt_dir),
        "--policy_class", "ACT", "--kl_weight", "10", "--chunk_size", "100", "--hidden_dim", "512",
        "--batch_size", "8", "--dim_feedforward", "3200", "--num_epochs", str(a.num_epochs), "--lr", "1e-5",
        "--seed", str(a.seed)]
with open(os.path.join(a.ckpt_dir, "train_args.json"), "w") as f:
    json.dump({"argv": argv, "data": os.path.abspath(a.data), "num_episodes": n_eps, "act_repo": repo,
               "start": time.time()}, f, indent=1)
sys.argv = argv
runpy.run_path(os.path.join(repo, "imitate_episodes.py"), run_name="__main__")
