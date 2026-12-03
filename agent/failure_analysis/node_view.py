#!/usr/bin/env python3
"""Node view: the same data, with the privileged code's nodes in place of the task's stages.

The stage-level attribution (attribute.py) learns everything from one thing per run: the frame at which each
stage completes. This writes copies of the run's track files in which those completion frames are node
boundaries instead, so the attribution runs unchanged on nodes:

  demos   a node completes where the privileged code left it (the demos' recorded node_index)
  policy runs    a node completes where the run first moves past it; every frame is matched to the
                  privileged code's states and aligned to the privileged code's node order (nodes.align), checked on
                  held-out demos against their true labels (alignment_accuracy)
  task file       one stage per node, in the privileged code's order; each compares what the task stages it
                  overlaps in the demos compare (>= 20% of its frames), so *what* is compared stays the task's

Large datasets are not copied: the new files hold external links to the originals plus new stage_flags.

  python -m <package>.node_view --round <run dir with demo_tracks/, rollouts/<group>/, demos/demo.hdf5> \\
      --task task.json [--describe describe.json] --out <run dir>/node_view
"""
from __future__ import annotations

import argparse
import collections
import copy
import glob
import json
import os

import h5py
import numpy as np
from scipy.spatial import cKDTree

from . import steps as ST
from . import nodes as NO

HOLD = 30
MIN_OVERLAP = 0.2   # a task stage counts for a node when it covers >= 20% of the node's privileged code frames


def node_flags(labels_idx, n_nodes):
    """stage_flags for node boundaries: column k is on from the first frame the run is past node k"""
    T = len(labels_idx)
    flags = np.zeros((T, n_nodes), bool)
    for k in range(n_nodes - 1):
        past = np.where(labels_idx > k)[0]
        if len(past):
            flags[past[0]:, k] = True
    return flags


def demo_node_flags(labels_idx, n_nodes):
    """node_flags of a (successful) demo: at its last frame every node before the last counts as complete.
    A demo recorded up to the first successful step can end inside a node that the program would still finish
    (Transport: success lands during payload_place.release), and that node must not make the demo incomplete."""
    flags = node_flags(labels_idx, n_nodes)
    if len(flags):
        flags[-1, :-1] = True
    return flags


def link_copy(src, dst, flags_by_key, root=""):
    """dst: every group of src as external links to its datasets/subgroups, with new stage_flags"""
    with h5py.File(src, "r") as fs, h5py.File(dst, "w") as fd:
        gs = fs[root] if root else fs
        gd = fd.require_group(root) if root else fd
        for k, v in gs.attrs.items():
            gd.attrs[k] = v
        for key in gs:
            if key not in flags_by_key:
                continue
            g = gs[key]; n = gd.create_group(key)
            for a, v in g.attrs.items():
                n.attrs[a] = v
            for item in g:
                if item != "stage_flags":
                    n[item] = h5py.ExternalLink(os.path.abspath(src), f"{g.name}/{item}")
            n.create_dataset("stage_flags", data=flags_by_key[key].astype(np.uint8))



def occurrences(lab):
    """A graph may run the same node name more than once in one demo (LIBERO-10 task 1 picks two objects
    with the same open/rotate_align/descend/close/transport_move nodes). Stage ids must be unique, so the k-th visit of a
    node (k >= 2) is labelled NAME#k; a demo that visits every node once is unchanged."""
    out = np.array(lab, object).copy()
    seen = collections.Counter()
    for name, a, b in NO.windows(list(lab)):
        seen[name] += 1
        if seen[name] > 1:
            out[a:b] = f"{name}#{seen[name]}"
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--describe")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    R, O = a.round, a.out
    os.makedirs(O, exist_ok=True)
    demo_file = os.path.realpath(f"{R}/demos/demo.hdf5")
    task = json.load(open(a.task)); stages = [s["id"] for s in task["stages"]]

    demo_eps = NO.load(f"{R}/demo_tracks/*.hdf5")
    labels = {k: occurrences(v) for k, v in NO.node_labels(demo_file).items()}
    demo_eps = [e for e in demo_eps if e["seed"] in labels and len(labels[e["seed"]]) >= len(e["pos/gripper"])]
    for e in demo_eps:
        e["node"] = labels[e["seed"]][:len(e["pos/gripper"])]
    desc = json.load(open(a.describe)) if a.describe else ST.auto_describe(demo_eps)
    seqs = collections.Counter(tuple(w[0] for w in NO.windows(e["node"])) for e in demo_eps)
    order = list(seqs.most_common(1)[0][0])
    idx_of = lambda lab: np.array([order.index(x) if x in order else -1 for x in lab])

    def mono(ix):
        """a node not in the main order keeps the run in the node it was in"""
        out = ix.copy()
        for t in range(1, len(out)):
            if out[t] < 0:
                out[t] = out[t - 1]
        out[out < 0] = 0
        return out

    # ---- matching reference (every privileged code frame -> its node), as in nodes.py
    hold = demo_eps[-HOLD:] if len(demo_eps) > 2 * HOLD else []
    fit = demo_eps[:-HOLD] if hold else demo_eps
    FT = np.concatenate([ST.features(e, desc) for e in fit]); NT = np.concatenate([e["node"] for e in fit])
    mu, sd = FT.mean(0), FT.std(0) + 1e-6
    rng = np.random.default_rng(0)
    trees = {}
    for nd in sorted(set(NT)):          # sorted: the subsample must not depend on Python's hash order
        ii = np.where(NT == nd)[0]
        if len(ii) > NO.PER_NODE:
            ii = np.sort(rng.choice(ii, NO.PER_NODE, replace=False))
        trees[nd] = cKDTree((FT[ii] - mu) / sd)
    acc = None
    if hold:
        ok = tot = 0
        for e in hold:
            pred = NO.align((ST.features(e, desc)[::NO.STRIDE] - mu) / sd, trees, order, None)
            true = e["node"][::NO.STRIDE]
            ok += sum(p == t for p, t in zip(pred, true)); tot += len(true)
        acc = ok / max(1, tot)

    # ---- task file: one stage per node, feature definitions from the most-overlapping task stage
    overlap = collections.defaultdict(collections.Counter)
    for e in demo_eps:
        st = ST.stage_index(len(e["flags"]), ST.done_at(e["flags"]), len(stages))
        for nd, s in zip(e["node"], st):
            overlap[nd][stages[s]] += 1
    by_id = {s["id"]: s for s in task["stages"]}
    node_task = copy.deepcopy(task)
    node_task["stages"] = []
    stage_of = {}
    from .features import localization_contract
    contract = localization_contract(task)
    node_contract = {k: v for k, v in contract.items() if k != "stages"}
    node_contract["stages"] = {}
    for nd in order:
        tot = sum(overlap[nd].values())
        srcs = [s for s in stages if overlap[nd][s] >= MIN_OVERLAP * tot] or [overlap[nd].most_common(1)[0][0]]
        main_src = overlap[nd].most_common(1)[0][0]
        srcs = [main_src] + [s for s in srcs if s != main_src]
        stage_of[nd] = {s: round(overlap[nd][s] / tot, 2) for s in srcs}
        row = copy.deepcopy(by_id[main_src]); row["id"] = nd
        node_task["stages"].append(row)
        spec = copy.deepcopy(contract["stages"][main_src])
        names = {f["name"] for f in spec["features"]}
        for s2 in srcs[1:]:                       # compare everything the overlapped stages compare
            for f in contract["stages"][s2]["features"]:
                if f["name"] not in names:
                    spec["features"].append(copy.deepcopy(f)); names.add(f["name"])
        node_contract["stages"][nd] = spec
    node_task["ood_localization"] = node_contract
    json.dump(node_task, open(f"{O}/task.json", "w"), indent=1)

    # ---- privileged code tracks and demo file with node boundaries
    flags_t = {}
    for e in demo_eps:
        flags_t[e["seed"]] = demo_node_flags(mono(idx_of(e["node"])), len(order))
    os.makedirs(f"{O}/demo_tracks", exist_ok=True)
    for fn in sorted(glob.glob(f"{R}/demo_tracks/*.hdf5")):
        with h5py.File(fn, "r") as f:
            keys = {k: flags_t[int(f[k].attrs.get("seed", -1))] for k in f if int(f[k].attrs.get("seed", -1)) in flags_t}
        link_copy(os.path.realpath(fn), f"{O}/demo_tracks/{os.path.basename(fn)}", keys)
    os.makedirs(f"{O}/demos", exist_ok=True)
    with h5py.File(demo_file, "r") as f:
        keys = {}
        for k in f["data"]:
            s = int(f["data"][k].attrs["seed"])
            if s in labels:
                keys[k] = demo_node_flags(mono(idx_of(labels[s])), len(order))
    link_copy(demo_file, f"{O}/demos/demo.hdf5", keys, root="data")

    # ---- policy runs: align, then node boundaries
    n_runs = 0
    for d in sorted(glob.glob(f"{R}/rollouts/*/")):
        lab = os.path.basename(d.rstrip("/"))
        os.makedirs(f"{O}/rollouts/{lab}", exist_ok=True)
        for fn in sorted(glob.glob(f"{d}shard_*.hdf5")):
            keys = {}
            for e in NO.load(fn):
                T = len(e["pos/gripper"])
                lab_s = NO.align((ST.features(e, desc)[::NO.STRIDE] - mu) / sd, trees, order, None)
                lab_f = np.repeat(np.array(lab_s, object), NO.STRIDE)[:T]
                keys[e["id"]] = node_flags(idx_of(lab_f), len(order))
                n_runs += 1
            link_copy(os.path.realpath(fn), f"{O}/rollouts/{lab}/{os.path.basename(fn)}", keys)
    meta = {"order": order, "orders_seen": len(seqs), "alignment_accuracy": acc, "stage_of_node": stage_of,
            "describe": desc, "policy_runs": n_runs}
    json.dump(meta, open(f"{O}/node_view.json", "w"), indent=1)
    print(json.dumps({k: meta[k] for k in ("order", "alignment_accuracy", "stage_of_node", "policy_runs")}))


if __name__ == "__main__":
    main()
