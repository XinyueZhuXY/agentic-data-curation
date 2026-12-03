#!/usr/bin/env python3
"""fx select for the multi-task RoboTwin pi0.5 setting: a data set of chosen demos of another, as links (no copy).

    rt10_select.py SRC_DATA_DIR 3,4,17,... OUT_DATA_DIR

Demo k of SRC = SRC/rt_raw/index.json[k] = [task, seed, episode i of that task] (= demo.hdf5's data/demo_k).
OUT/rt_raw/<task>/demo_clean/{data/episode<j>.hdf5, instructions/episode<j>.json} -> the chosen episodes (renumbered
per task in index order), OUT/rt_raw/{index.json, episodes.json}, OUT/demo_stats.json; OUT/demo.hdf5 (low-dimensional)
when SRC has one.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

src, spec, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
index = json.load(open(src / "rt_raw" / "index.json"))
keep = [int(x) for x in spec.split(",") if x != ""]
new_index, per, frames = [], {}, 0
for k in keep:
    t, seed, i = index[k]
    j = per.get(t, 0); per[t] = j + 1
    s = src / "rt_raw" / t / "demo_clean"
    d = out / "rt_raw" / t / "demo_clean"
    (d / "data").mkdir(parents=True, exist_ok=True); (d / "instructions").mkdir(parents=True, exist_ok=True)
    os.symlink(os.path.realpath(s / "data" / f"episode{i}.hdf5"), d / "data" / f"episode{j}.hdf5")
    os.symlink(os.path.realpath(s / "instructions" / f"episode{i}.json"), d / "instructions" / f"episode{j}.json")
    new_index.append([t, seed, j])
for t in per:
    d = out / "rt_raw" / t / "demo_clean"
    json.dump([s for tt, s, _ in new_index if tt == t], open(d / "seeds.json", "w"))
json.dump(new_index, open(out / "rt_raw" / "index.json", "w"))
json.dump(per, open(out / "rt_raw" / "episodes.json", "w"), indent=1)
stats = {"num_demos": len(keep), "per_task": per, "source": str(src), "indices": keep}
if (src / "demo.hdf5").exists():
    here = Path(__file__).resolve().parent
    subprocess.run([sys.executable, str(here / "mix.py"), str(out / "demo.hdf5"), f"{src}/demo.hdf5@{spec}",
                    "--stats", str(out / "demo_stats.json")], check=True)
    stats.update({k: v for k, v in json.load(open(out / "demo_stats.json")).items() if k not in stats})
json.dump(stats, open(out / "demo_stats.json", "w"), indent=1)
print(f"selected {len(keep)} demos {per} -> {out}")
