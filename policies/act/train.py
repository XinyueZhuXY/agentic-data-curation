"""ACT (LeRobot v0.4.4 ACT model, fixed recipe policies/recipes/act_lerobot.yaml), called by policies/train.py --policy act.

Runs train_image_act.py (this directory) on a robomimic-layout HDF5 with RGB observations.

RUN_DIR layout:
    policy.json                  data, resolved recipe, seed, steps, command
    train/model_epoch_<E>.pt     every 10% of training (E = epochs of steps_per_epoch steps)
    train/norm_stats.json
    checkpoints/last.pt          symlink to the final epoch
    data_merged.hdf5             only when several --data paths are given
    DONE
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
RECIPE = HERE.parents[0] / "recipes" / "act_lerobot.yaml"


def load_recipe(opts):
    recipe = yaml.safe_load(open(RECIPE))
    for item in opts or []:
        k, _, v = item.partition("=")
        v = yaml.safe_load(v)
        if k in ("n_action_steps", "num_workers"):
            recipe[k] = v
        elif k in ("image_keys", "proprio_keys", "student_env"):  # dataset-specific (cameras, joint state)
            recipe["args"][k] = v
        else:
            raise SystemExit(f"the act recipe is fixed; only n_action_steps (inference), num_workers and the dataset "
                             f"keys image_keys, proprio_keys, student_env may be set, got {k}")
    return recipe


def run(args) -> int:
    import torch
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    recipe = load_recipe(args.opt)
    steps = args.steps or recipe["steps"]
    a = recipe["args"]
    spe = int(a["steps_per_epoch"])
    epochs = max(1, steps // spe)
    data = [os.path.abspath(p) for p in args.data.split(",") if p]
    if len(data) > 1:
        from policies.bcrnn.train import merge
        keys = a["proprio_keys"].split(",") + a["image_keys"].split(",")
        path = merge(data, str(out / "data_merged.hdf5"), keys)
    else:
        path = data[0]
    py = os.environ.get("ACT_PYTHON", sys.executable)
    cmd = [py, "train_image_act.py", "--dataset", path, "--out", str(out / "train"), "--seed", str(args.seed),
           "--epochs", str(epochs), "--save_every", str(max(1, epochs // 10)), "--num_workers", str(recipe["num_workers"])]
    a = dict(a)
    full = int(recipe["steps"])
    if epochs * spe < full:  # shorter runs: compress the warm-up in proportion; the cosine already spans the run
        a["warmup_steps"] = max(1, round(int(a["warmup_steps"]) * epochs * spe / full))
    for k, v in a.items():
        if isinstance(v, bool):
            if v:
                cmd.append(f"--{k}")
        else:
            cmd += [f"--{k}", str(v)]
    import h5py
    with h5py.File(path, "r") as f:   # per-camera image size (H, W) of the training images; evaluations use the same
        g = f["data"][sorted(f["data"], key=lambda x: int(x.split("_")[1]))[0]]["obs"]
        image_hw = {k: list(g[k].shape[1:3]) for k in str(a.get("image_keys") or "").split(",") if k in g}
    meta = dict(policy="act", data=data, train_file=path, seed=args.seed, steps=epochs * spe, recipe=recipe, command=cmd,
                image_hw=image_hw,
                started=time.strftime("%Y-%m-%d %H:%M:%S"),
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")
    (out / "policy.json").write_text(json.dumps(meta, indent=1))
    env = dict(os.environ, HDF5_USE_FILE_LOCKING="FALSE")
    print(" ".join(cmd), flush=True)
    rc = subprocess.call(cmd, cwd=str(HERE), env=env)
    if rc:
        return rc
    final = out / "train" / f"model_epoch_{epochs}.pt"
    if not final.exists():
        raise SystemExit(f"final checkpoint {final} not found")
    (out / "checkpoints").mkdir(exist_ok=True)
    last = out / "checkpoints" / "last.pt"
    if last.is_symlink() or last.exists():
        last.unlink()
    last.symlink_to(os.path.relpath(final, last.parent))
    meta["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (out / "policy.json").write_text(json.dumps(meta, indent=1))
    (out / "DONE").write_text(meta["finished"] + "\n")
    return 0
