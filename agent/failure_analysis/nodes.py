"""Privileged code-node helpers: load track files, the privileged code's per-step node labels, per-window motion measures,
and aligning a policy run to the privileged code's node order."""
from __future__ import annotations

import glob
import json
import math

import h5py
import numpy as np

from . import steps as ST

STRIDE = 2           # policy frames are aligned every STRIDE frames
PER_NODE = 800       # privileged code frames kept per node for matching
ADV, SKIP, BACK = 3.0, 12.0, 12.0  # alignment penalties: next node / each node skipped / going back


def load(path_glob, with_states=False):
    eps = []
    for fn in sorted(glob.glob(path_glob)):
        with h5py.File(fn, "r") as f:
            for k in f:
                g = f[k]; t = g["tracks"]
                d = {"id": k, "seed": int(g.attrs.get("seed", -1)), "flags": g["stage_flags"][()].astype(bool),
                     "success": bool(g.attrs.get("success", True)), "joints": t["joints"][()].astype(float)}
                for grp in ("pos", "rot", "booleans", "scalars"):
                    for kk in t.get(grp, {}):
                        d[f"{grp}/{kk}"] = t[grp][kk][()]
                if with_states and "states" in g:
                    d["states"] = g["states"][()]
                eps.append(d)
    return eps


def node_labels(demo_file):
    out = {}
    with h5py.File(demo_file, "r") as f:
        for k in f["data"]:
            g = f["data"][k]
            if "node_index" in g or "step_index" in g:
                names = ST.short_names(json.loads(g.attrs["node_names" if "node_names" in g.attrs else "step_names"]))
                out[int(g.attrs["seed"])] = np.array([names[i] for i in g["node_index" if "node_index" in g else "step_index"][()]], object)
    return out


def demo_states(demo_file, seeds):
    out = {}
    with h5py.File(demo_file, "r") as f:
        for k in f["data"]:
            g = f["data"][k]
            s = int(g.attrs["seed"])
            if s in seeds:
                out[s] = g["states"][()]
    return out


# ---------------------------------------------------------------- per-window measures
def rot_angle(R1, R2):
    c = (np.trace(R1.T @ R2) - 1) / 2
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def measures(ep, a, b, main):
    """hand path ratio, reversals, joint path, wrist rotation over frames [a, b)"""
    g = ep["pos/gripper"][a:b].astype(float)
    if len(g) < 3:
        return {"path_ratio": 1.0, "reversals": 0, "joint_path": 0.0, "wrist_rot": 0.0}
    step = np.diff(g, axis=0)
    path = float(np.linalg.norm(step, axis=1).sum())
    disp = float(np.linalg.norm(g[-1] - g[0]))
    v = np.linalg.norm(step, axis=1)
    v = ST.smooth(v) if len(v) >= 5 else v
    moving = v > 1e-3
    dirs = step[moving]
    rev = int(sum(1 for i in range(1, len(dirs)) if np.dot(dirs[i], dirs[i - 1]) < 0)) if len(dirs) > 1 else 0
    jp = float(np.abs(np.diff(ep["joints"][a:b], axis=0)).sum())
    R = ep["rot/gripper"][a:b].astype(float)
    wr = float(sum(rot_angle(R[i - 1], R[i]) for i in range(1, len(R))))
    return {"path_ratio": path / max(disp, 0.01), "reversals": rev, "joint_path": jp, "wrist_rot": wr}


def windows(labels):
    out, a = [], 0
    for t in range(1, len(labels) + 1):
        if t == len(labels) or labels[t] != labels[a]:
            out.append((labels[a], a, t)); a = t
    return out


# ---------------------------------------------------------------- alignment
def align(Xs, trees, order, prog_t):
    """align a policy run (features, stride-sampled) to the privileged code's nodes: mostly forward through the
    privileged code's order, but a run may also skip ahead or go back to an earlier node (e.g. drops the object)"""
    J = len(order)
    C = np.stack([trees[nd].query(Xs, k=1)[0] for nd in order], 1)
    ii, jj = np.meshgrid(np.arange(J), np.arange(J), indexing="ij")      # from i to j
    Tr = np.where(jj == ii, 0.0, np.where(jj > ii, ADV + SKIP * (jj - ii - 1), BACK))
    D = C[0] + np.where(np.arange(J) == 0, 0.0, ADV + SKIP * np.maximum(0, np.arange(J) - 1))
    B = np.zeros((len(Xs), J), int)
    for t in range(1, len(Xs)):
        M = D[:, None] + Tr
        B[t] = M.argmin(0); D = M.min(0) + C[t]
    j = int(np.argmin(D)); path = [j]
    for t in range(len(Xs) - 1, 0, -1):
        j = B[t, j]; path.append(j)
    return [order[j] for j in path[::-1]]
