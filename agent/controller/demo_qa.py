#!/usr/bin/env python3
"""Quick quality report of a demo set, written beside it after every collect (free; shown by `fx status`).

    demo_qa.py demo.hdf5 --out demo_qa.json

Per privileged code step (step_names / node_names, when the demos have them): how many demos visit it, median and 90th
percentile length, and the longest stretch of identical consecutive commands (a "hold": the policy sees nothing
that tells it when the hold ends unless the scene changes). Per demo set: length percentiles, demos with a hold of
>= 10 steps, perturbed demos. Thresholds are descriptive, not rules.
"""
from __future__ import annotations

import argparse
import json

import h5py
import numpy as np

HOLD = 10


def longest_hold(actions: np.ndarray, tol: float = 1e-6) -> int:
    if len(actions) < 2:
        return len(actions)
    same = np.all(np.abs(np.diff(actions, axis=0)) <= tol, axis=1)
    best = run = 0
    for s in same:
        run = run + 1 if s else 0
        best = max(best, run)
    return best + 1 if best else 1


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("demos"); p.add_argument("--out", required=True)
    a = p.parse_args()
    lengths, holds, perturbed = [], [], 0
    steps: dict[str, dict] = {}
    with h5py.File(a.demos, "r") as f:
        for k in f["data"]:
            g = f["data"][k]
            act = g["actions"][()]
            lengths.append(len(act))
            holds.append(longest_hold(act))
            if "perturbed" in g and bool(np.any(g["perturbed"][()])):
                perturbed += 1
            names_attr = g.attrs.get("step_names", g.attrs.get("node_names"))
            idx = g["step_index"][()] if "step_index" in g else (g["node_index"][()] if "node_index" in g else None)
            if names_attr is None or idx is None:
                continue
            names = json.loads(names_attr)
            for i in np.unique(idx):
                if i < 0:
                    continue
                mask = idx == i
                s = steps.setdefault(names[int(i)], {"demos": 0, "lengths": [], "holds": []})
                s["demos"] += 1
                s["lengths"].append(int(mask.sum()))
                s["holds"].append(longest_hold(act[mask]))
    L = np.asarray(lengths)
    H = np.asarray(holds)
    per_step = {n: {"demos": s["demos"], "len_median": float(np.median(s["lengths"])),
                    "len_p90": float(np.percentile(s["lengths"], 90)), "longest_hold_median": float(np.median(s["holds"])),
                    "longest_hold_max": int(max(s["holds"])), f"demos_with_hold_ge_{HOLD}": int(sum(h >= HOLD for h in s["holds"]))}
                for n, s in sorted(steps.items(), key=lambda kv: -kv[1]["demos"])}
    summary = {"demos": len(L), "length_p10_p50_p90": [float(np.percentile(L, q)) for q in (10, 50, 90)] if len(L) else [],
               f"demos_with_hold_ge_{HOLD}": int((H >= HOLD).sum()), "longest_hold_max": int(H.max()) if len(H) else 0,
               "perturbed_demos": perturbed, "demo_steps": len(per_step)}
    json.dump({"summary": summary, "per_step": per_step}, open(a.out, "w"), indent=1)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
