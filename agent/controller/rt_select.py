#!/usr/bin/env python3
"""rt_select.py SRC_DIR SEL OUT_DIR TASK: a RoboTwin data set made of chosen native episodes of SRC_DIR, as a folder of
symlinks (episode<i>.hdf5, in the chosen order) that policies/dp_robotwin/train.py reads like any SPEC folder.
SEL uses that trainer's own selection syntax and file order ("0-8,12"); writes OUT_DIR/../demo_stats.json."""
import json
import os
import sys
from pathlib import Path

src, sel, out, task = sys.argv[1:5]
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from policies.dp_robotwin.train import select  # noqa: E402

files = select(f"{src}:{sel}", task)
os.makedirs(out, exist_ok=True)
for i, f in enumerate(files):
    os.symlink(os.path.realpath(f), os.path.join(out, f"episode{i}.hdf5"))
json.dump({"num_demos": len(files), "source": src, "selection": sel}, open(Path(out).parent / "demo_stats.json", "w"))
print(f"selected {len(files)} episodes -> {out}")
