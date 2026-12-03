"""Original ACT (tonyzhaozh/act), called by policies/train.py --policy act_official.

--data DIR[,DIR...]: folders of episode_<i>.hdf5 in the ACT repo's layout (benchmarks/aloha/render_demos.py output,
or the official data); they are linked into RUN/data_merged as episode_0..episode_{N-1} in the given order.
--steps = training epochs (the repo's unit; the official recipe is 2000). The recipe is fixed (no --opt).
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run(args) -> int:
    if args.opt:
        raise SystemExit("act_official: the recipe is fixed (the ACT README training command); no --opt")
    out = Path(args.out).resolve()
    merged = out / "data_merged"
    merged.mkdir(parents=True, exist_ok=True)
    i = 0
    for d in [x for x in str(args.data).split(",") if x]:
        d = Path(d).resolve()
        eps = sorted((f for f in d.glob("episode_*.hdf5")), key=lambda f: int(f.stem.split("_")[1]))
        if not eps:
            raise SystemExit(f"{d}: no episode_*.hdf5")
        for f in eps:
            link = merged / f"episode_{i}.hdf5"
            if link.is_symlink() or link.exists():
                link.unlink()
            link.symlink_to(f)
            i += 1
    cmd = [sys.executable, str(HERE / "train_official.py"), "--data", str(merged), "--ckpt-dir", str(out), "--seed",
           str(args.seed), "--num-epochs", str(args.steps), "--num-episodes", str(i)]
    print(" ".join(cmd), flush=True)
    return subprocess.call(cmd)
