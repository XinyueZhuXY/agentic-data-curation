#!/usr/bin/env python3
"""mix.py OUT ITEM [ITEM ...] [--stats STATS.json]: one robomimic-layout file whose demos link into data sets.
ITEM = PATH (all demos), PATH:N (its first N demos) or PATH@i,j,... (those demo indices, 0-based, in file order).
Per demo: actions, states and every obs key are external links (no copy); `dones` and `rewards` are linked when
present and otherwise written (zeros, last done = 1), so data sets with and without them mix. Attributes come from
the first file. --stats writes {num_demos, num_frames, sources} (the data set's demo_stats.json for `select`)."""
import json
import sys

import h5py
import numpy as np

args = sys.argv[1:]
stats_path = None
if "--stats" in args:
    i = args.index("--stats")
    stats_path = args[i + 1]
    args = args[:i] + args[i + 2:]
out, items = args[0], args[1:]
with h5py.File(out, "w") as dst:
    data = dst.create_group("data")
    k, total = 0, 0
    for item in items:
        pick = None
        if "@" in item:
            path, spec = item.rsplit("@", 1)
            pick = [int(x) for x in spec.split(",") if x != ""]
            limit = None
        elif item.rsplit(":", 1)[-1].isdigit():
            path, lim = item.rsplit(":", 1)
            limit = int(lim)
        else:
            path, limit = item, None
        with h5py.File(path, "r") as src:
            for a, v in src["data"].attrs.items():
                if a not in data.attrs:
                    data.attrs[a] = v
            ordered = sorted(src["data"], key=lambda s: int(s.split("_")[-1]))
            keys = [ordered[i] for i in pick] if pick is not None else ordered[:limit]
            if limit and len(keys) < limit:
                sys.exit(f"{path} has only {len(keys)} demos, {limit} asked")
            for key in keys:
                s = src["data"][key]
                T = int(s["actions"].shape[0])
                g = data.create_group(f"demo_{k}")
                for a, v in s.attrs.items():
                    g.attrs[a] = v
                g.attrs["num_samples"] = T
                g.attrs["source"] = f"{path}:{key}"
                for name in ("actions", "states"):
                    g[name] = h5py.ExternalLink(path, f"data/{key}/{name}")
                for name in ("dones", "rewards"):
                    if name in s and s[name].shape == (T,):
                        g[name] = h5py.ExternalLink(path, f"data/{key}/{name}")
                    else:
                        v = np.zeros(T, dtype=np.int64 if name == "dones" else np.float64)
                        v[-1] = 1
                        g.create_dataset(name, data=v)
                for extra in ("step_index", "perturbed"):
                    if extra in s:
                        g[extra] = h5py.ExternalLink(path, f"data/{key}/{extra}")
                o = g.create_group("obs")
                for ok in s.get("obs", {}):
                    o[ok] = h5py.ExternalLink(path, f"data/{key}/obs/{ok}")
                total += T
                k += 1
    data.attrs["total"] = total
if stats_path:
    json.dump({"num_demos": k, "num_frames": total, "sources": items}, open(stats_path, "w"), indent=1)
print(f"mixed {k} demos, {total} frames -> {out}")
