#!/usr/bin/env python3
"""Convert robosuite_common/evaluate.py's recorded episodes (RECORDS/seed<S>.npz: states, actions, success) into
the failure analysis's layout: <dir of EVAL>/rollouts/shard_00.hdf5, groups ep_<S> with states, actions and attrs
seed, success, steps, model_file (the scene's MuJoCo model, rebuilt by resetting the benchmark env with the seed).
Run after every dev eval (every dev episode has its npz; the held-out split writes none): nothing to convert = exit 0.
The shard is written under a temporary name and renamed when complete; the converted npz files are then deleted
(fx video renders from the shard's states; the --record K mp4s stay in RECORDS/). An existing shard_00.hdf5 is kept
and extended (a re-run converts only new npz files).

    npz_to_rollouts.py --bench B --task T --records DIR --eval EVAL.json
"""
import argparse
import os
import shutil
import importlib
import json
import sys
from pathlib import Path

import h5py
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--bench", required=True); p.add_argument("--task", required=True)
p.add_argument("--records", required=True); p.add_argument("--eval", required=True)
a = p.parse_args()
files = sorted(Path(a.records).glob("seed*.npz"))


def drop_empty_records():
    try:
        Path(a.records).rmdir()   # only when empty (no --record K videos)
    except OSError:
        pass


if not files:
    drop_empty_records()
    sys.exit(0)
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
env = importlib.import_module(f"benchmarks.{a.bench}.env").make_env(a.task)
out = Path(a.eval).parent / "rollouts"
out.mkdir(exist_ok=True)
dst, tmp = out / "shard_00.hdf5", out / ".shard_00.hdf5.tmp"
if dst.exists():
    shutil.copy2(dst, tmp)
with h5py.File(tmp, "a") as h5:
    for f in files:
        seed = int(f.stem[4:])
        z = np.load(f)
        env.reset(seed)
        raw = getattr(env, "env", env)
        xml = raw.sim.model.get_xml()
        states, actions = z["states"], z["actions"]
        if f"ep_{seed}" in h5:
            del h5[f"ep_{seed}"]
        g = h5.create_group(f"ep_{seed}")
        g.create_dataset("states", data=states[: len(actions)], compression="gzip", compression_opts=1)
        g.create_dataset("actions", data=np.asarray(actions, np.float32))
        g.attrs.update(seed=seed, success=bool(z["success"]), steps=len(actions), model_file=xml)
os.replace(tmp, dst)
for f in files:
    f.unlink()
drop_empty_records()
print(f"{len(files)} recorded episodes -> {dst}")
