"""RoboTwin's own Diffusion Policy (policy/DP, official recipe) on any set of native episodes, inside one run directory.

  python -m policies.train --policy dp_robotwin --data SPEC[,SPEC...] --out RUN_DIR --steps 600 --seed 104 \
      [--opt task=pick_dual_bottles] [--opt expect=100]
  CUDA_VISIBLE_DEVICES=0 python -m policies.dp_robotwin.train --task TASK --data SPEC[,SPEC...] --out RUN_DIR
      --seed 104 [--expect 100] [--epochs E] [--smoke-epochs K]

SPEC = DIR or DIR:SEL. DIR holds RoboTwin-native episode files (episode<i>.hdf5, e.g. benchmarks/robotwin/
prepare_native.py's DATA_DIR/native, or seed<S>.hdf5 as in collect.py's OUT_native/episodes); "official" is short for
RoboTwin's own demos (data/TASK/demo_clean/data under $ROBOTWIN_ROOT). SEL picks files by position in that folder's sorted list: "0-24", "0+3+7",
"0-2;7", "10-" (default: all); "+" or ";" separate items inside one SEL (a bare number after a comma, "dir:0,3,7", is
read as part of the previous SEL). Files are taken in SPEC order and renumbered 0..N-1. --expect N fails unless exactly
N episodes were selected.

What it runs (recipe untouched, policies/recipes/dp_robotwin.yaml): the official policy/DP/process_data.py on a run-local copy
of RoboTwin's data layout (symlinks) -> zarr <task>-run-<N>.zarr under RUN_DIR/dp/policy/DP, then the official
policy/DP/train.py --config-name=robot_dp_14.yaml with policy/DP/train.sh's overrides, cwd RUN_DIR/dp/policy/DP,
hydra.run.dir RUN_DIR/hydra -> RUN_DIR/dp/policy/DP/checkpoints/<task>-run-<N>-<seed>/<epoch>.ckpt (last = 600.ckpt).
Nothing is written outside RUN_DIR. RUN_DIR/run.json lists the episodes used (source file + seed) and the checkpoint to
evaluate (benchmarks/robotwin/eval.py --ckpt).

Length: --steps (run) / --epochs (CLI) = training epochs, the recipe's unit; 600 is the official recipe. Another even E
runs the same recipe with every epoch-based schedule of robot_dp_14.yaml scaled by E/600: cosine LR decay length
(= len(loader) x num_epochs), warm-up (500 steps -> round(500 E/600)), checkpoints at E/2 and E. --smoke-epochs K
(plumbing tests only) also shrinks the batch to 16.
"""
from __future__ import annotations

import argparse
import datetime
import glob
import json
import os
import re
import subprocess
import sys
import time

RT = os.path.abspath(os.path.expanduser(os.environ.get("ROBOTWIN_ROOT", "RoboTwin")))
OFFICIAL_EPOCHS = 600


def _key(path):
    m = re.search(r"(?:episode|seed)(\d+)\.hdf5$", path)
    return int(m.group(1)) if m else path


def select(spec: str, task: str) -> list[str]:
    d, _, sel = spec.partition(":")
    if d == "official":
        d = os.path.join(RT, "data", task, "demo_clean", "data")
    files = sorted(glob.glob(os.path.join(d, "episode*.hdf5")) + glob.glob(os.path.join(d, "seed*.hdf5")), key=_key)
    if not files:
        raise SystemExit(f"no episode*.hdf5 / seed*.hdf5 in {d}")
    if not sel:
        return files
    idx = []
    for part in re.split(r"[+;,]", sel):
        if "-" in part:
            a, b = part.split("-")
            idx += list(range(int(a), int(b) + 1 if b else len(files)))
        else:
            idx.append(int(part))
    return [files[i] for i in idx]


def split_specs(data: str | None, data_file: str | None) -> list[str]:
    """Specs from --data (comma-separated; inside a selection use + or ;) and/or --data-file (one spec per line).
    A comma followed by a bare number/range continues the previous spec's selection,
    so "dir:0,3,7" means episodes 0, 3, 7 of dir."""
    specs = []
    for tok in (data.split(",") if data else []):
        tok = tok.strip()
        if specs and re.fullmatch(r"\d+(-\d*)?", tok) and ":" in specs[-1]:
            specs[-1] += "+" + tok
        elif tok:
            specs.append(tok)
    if data_file:
        for line in open(data_file):
            line = line.split("#", 1)[0].strip()
            if line:
                specs.append(line)
    if not specs:
        raise SystemExit("give --data and/or --data-file")
    return specs


def episode_seed(path):
    import h5py
    with h5py.File(path, "r") as f:
        if "seed" in f.attrs:
            return int(f.attrs["seed"])
    m = re.search(r"seed(\d+)\.hdf5$", os.path.realpath(path))
    return int(m.group(1)) if m else None


def infer_task(specs: list[str]) -> str | None:
    """The task recorded by collect.py (demo.hdf5 env_args env_name) next to the first SPEC's episode folder."""
    import h5py
    for spec in specs:
        d = os.path.abspath(spec.partition(":")[0])
        for cand in (os.path.join(d, "demo.hdf5"), os.path.join(os.path.dirname(d), "demo.hdf5"),
                     os.path.join(os.path.dirname(os.path.dirname(d)), "demo.hdf5")):
            if os.path.isfile(cand):
                with h5py.File(cand, "r") as f:
                    if "env_args" in f["data"].attrs:
                        return json.loads(f["data"].attrs["env_args"])["env_name"]
    return None


def train(task: str, specs: list[str], out: str, seed: int, expect: int | None = None, epochs: int | None = None,
          smoke_epochs: int | None = None) -> int:
    if epochs == OFFICIAL_EPOCHS:
        epochs = None
    out = os.path.abspath(out)
    os.makedirs(out, exist_ok=True)
    eps = [f for spec in specs for f in select(spec, task)]
    if expect is not None and len(eps) != expect:
        raise SystemExit(f"selected {len(eps)} episodes, expected {expect}")
    N = len(eps)
    env = dict(os.environ, PYTHONWARNINGS="ignore::UserWarning")
    t0 = time.time()
    info = {"arch": "dp", "task": task, "seed": seed, "data": ",".join(specs), "n_episodes": N,
            "episodes": [{"file": os.path.realpath(p), "seed": episode_seed(p)} for p in eps],
            "smoke_epochs": smoke_epochs, "epochs": epochs or OFFICIAL_EPOCHS,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "started": datetime.datetime.now().isoformat(timespec="seconds")}
    json.dump(info, open(os.path.join(out, "run.json"), "w"), indent=1)

    tree = os.path.join(out, "dp")
    cfg = "run"
    src = os.path.join(tree, "data", task, cfg, "data")
    cwd = os.path.join(tree, "policy", "DP")
    os.makedirs(src, exist_ok=True)
    os.makedirs(cwd, exist_ok=True)
    for i, p in enumerate(eps):
        link = os.path.join(src, f"episode{i}.hdf5")
        if os.path.lexists(link):
            os.remove(link)
        os.symlink(os.path.realpath(p), link)
    rc = subprocess.call([sys.executable, os.path.join(RT, "policy", "DP", "process_data.py"), task, cfg,
                          str(N)], cwd=cwd, env=env)
    if rc != 0:
        raise SystemExit(f"DP process_data failed ({rc})")
    zarr = os.path.join(cwd, "data", f"{task}-{cfg}-{N}.zarr")
    over = [f"task.name={task}", f"task.dataset.zarr_path={zarr}", "training.debug=False",
            f"training.seed={seed}", "training.device=cuda:0", f"exp_name={task}-robot_dp-train",
            "logging.mode=offline", f"setting={cfg}", f"expert_data_num={N}", "head_camera_type=D435",
            f"hydra.run.dir={os.path.join(out, 'hydra')}"]
    n_epochs = OFFICIAL_EPOCHS
    if epochs:
        # scale every epoch-based schedule of robot_dp_14.yaml by E/600. num_epochs sets the cosine LR decay length
        # (steps = len(loader) * num_epochs); warm-up (500 steps) is scaled the same way; checkpoints at E/2 and E as
        # the official 300 and 600; val_every 1 and sample_every 5 stay as is.
        n_epochs = epochs
        if epochs < 2 or epochs % 2:
            raise SystemExit("epochs must be an even number >= 2")
        over += [f"training.num_epochs={epochs}", f"training.checkpoint_every={epochs // 2}",
                 f"training.lr_warmup_steps={max(1, round(500 * epochs / OFFICIAL_EPOCHS))}"]
    if smoke_epochs:
        n_epochs = smoke_epochs
        over += [f"training.num_epochs={smoke_epochs}", f"training.checkpoint_every={smoke_epochs}",
                 "dataloader.batch_size=16", "val_dataloader.batch_size=16"]
    env.update(HYDRA_FULL_ERROR="1", WANDB_MODE="offline", WANDB_DIR=out)
    rc = subprocess.call([sys.executable, os.path.join(RT, "policy", "DP", "train.py"),
                          "--config-name=robot_dp_14.yaml"] + over, cwd=cwd, env=env)
    ckpt = os.path.join(cwd, "checkpoints", f"{task}-{cfg}-{N}-{seed}", f"{n_epochs}.ckpt")
    info.update(exit=rc, ckpt=ckpt, ckpt_exists=os.path.exists(ckpt), wall_h=round((time.time() - t0) / 3600, 3),
                finished=datetime.datetime.now().isoformat(timespec="seconds"))
    json.dump(info, open(os.path.join(out, "run.json"), "w"), indent=1)
    print(json.dumps({k: info[k] for k in ("task", "seed", "n_episodes", "exit", "ckpt", "ckpt_exists", "wall_h")}))
    return rc


def _opts(args) -> dict:
    out = {}
    for o in getattr(args, "opt", None) or []:
        k, sep, v = str(o).partition("=")
        if not sep:
            raise SystemExit(f"--opt {o!r}: expected key=value")
        out[k.strip().replace("-", "_")] = v.strip()
    bad = set(out) - {"task", "expect", "smoke_epochs"}
    if bad:
        raise SystemExit(f"dp_robotwin: unknown --opt keys {sorted(bad)} (the recipe is fixed; keys: task, expect, "
                         "smoke_epochs)")
    return out


def run(args) -> int:
    """policies/train.py entry: --steps = epochs (600 = official), --opt task=TASK (else read from demo.hdf5),
    --opt expect=N."""
    o = _opts(args)
    specs = split_specs(args.data, None)
    task = o.get("task") or infer_task(specs)
    if not task:
        raise SystemExit("dp_robotwin: give --opt task=TASK (no demo.hdf5 next to the data to read it from)")
    return train(task, specs, args.out, int(args.seed), int(o["expect"]) if o.get("expect") else None,
                 int(args.steps) if args.steps else None, int(o["smoke_epochs"]) if o.get("smoke_epochs") else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--data", default=None)
    ap.add_argument("--data-file", default=None, help="one SPEC per line (# comments allowed)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--expect", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None,
                    help="recipe length in epochs (default: the official 600); every epoch-based schedule scales by E/600")
    ap.add_argument("--smoke-epochs", type=int, default=None)
    a = ap.parse_args()
    sys.exit(train(a.task, split_specs(a.data, a.data_file), a.out, a.seed, a.expect, a.epochs, a.smoke_epochs))


if __name__ == "__main__":
    main()
