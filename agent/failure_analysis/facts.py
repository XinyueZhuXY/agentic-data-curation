#!/usr/bin/env python3
"""Measured facts for the failure analysis. Task-agnostic: reads a node view (node_view.py) and its
attr.json; needs only the task description every task provides (objects, surfaces, goal, articulated joints).

Facts (each is a measurement, never a diagnosis):

  moments          events the privileged code performs in a node in >= 50% of its demos (an object grasped,
                   released, or a held object first touching a surface). At each one, the quantities that best tell
                   failed from successful policy runs (rank separation >= 0.65), binned by distance beyond the privileged code
                   range (5th-95th percentile of the demos), with:
                     sides             how many runs beyond the range lie below it and above it
                     spread/tolerance  how far beyond the demo range the failure rate stays near its
                                       in-range value ("tolerance seen"), and how far beyond it 90% of the
                                       policy runs are ("policy spread")
                     approach profile  the same quantity 40, 20 and 10 steps before the event and at it
                                       (median of demos, successful and failed runs)
  modes     a learnability risk: per node, a choice of the privileged code that splits its demos into two
                   clear groups (>= 10% each) by how the node ends (e.g. two grasp angles): the hand's heading
                   relative to an object, the node's length, or the number of still steps before the node ends;
                   with each group's length and still steps, and the failure rate of policy runs that end the node
                   in each group (the other learnability risks: risks.py)
  runs.csv         one row per recorded policy run: seed, episode, success, failure-start node, last state,
                   every moment quantity

  python -m <package>.facts --view <node_view dir> --out facts.json --csv runs.csv
"""
from __future__ import annotations

import argparse
import collections
import csv
import glob
import json
import math
import os

import numpy as np

from . import steps as ST
from . import nodes as NO
from .events import auc, events_of, label, quantities
from .risks import node_windows

CANON = 0.5           # an event belongs to a node when the privileged code does it there in >= 50% of the node's demos
MIN_N = 10            # failed and successful policy runs needed at a moment to compare them
MAX_Q = 2             # quantities reported per moment
MIN_AUC = 0.65        # a quantity is reported only if it separates failed from successful runs at least this well
FLOOR = {"mm": 2.0, "deg": 2.0}   # smallest bin width per unit
NEAR = 0.10           # "tolerance seen": failure rate within 10 points of the in-range rate
PROFILE = (40, 20, 10, 0)         # steps before the event for the approach profile
STILL_FRAC = 0.25     # still = hand slower than 25% of the privileged code's normal moving speed, gripper and wrist not moving
STILL_TURN = 1.0      # wrist turning less than this many degrees per step
MODE_SHARE = 0.10     # each mode of the privileged code holds >= 10% of the node's demos
MODE_GAP = {"heading": 25.0, "length": 15.0, "still": 10.0}   # smallest gap between two modes (deg / steps)
MAX_MODES = 2         # mode features reported per node


def unit(qn):
    return "mm" if "(mm)" in qn else "deg" if "(deg)" in qn else ""


# ---------------------------------------------------------------- per-step signals

def hand_speed(ep):
    g = ep["pos/gripper"].astype(float)
    return np.r_[0.0, np.linalg.norm(np.diff(g, axis=0), axis=1)]


def turn_speed(ep):
    """wrist rotation per step (degrees)"""
    R = ep["rot/gripper"].astype(float)
    c = (np.einsum("tij,tij->t", R[1:], R[:-1]) - 1) / 2
    return np.r_[0.0, np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))]


def still_mask(ep, normal):
    """hand slower than STILL_FRAC x normal moving speed, the gripper opening not changing, the wrist not turning"""
    op = ep["scalars/gripper.opening"].astype(float)
    dop = np.r_[0.0, np.abs(np.diff(op))]
    return (hand_speed(ep) < STILL_FRAC * normal) & (dop < 0.5) & (turn_speed(ep) < STILL_TURN)


def trailing_still(mask, s0, s1):
    n = 0
    for t in range(s1 - 1, s0 - 1, -1):
        if not mask[t]:
            break
        n += 1
    return n


def heading(ep, t, o):
    """angle between the gripper's jaw axis and the object's x axis, seen from above, folded to [0, 180)"""
    g = ep["rot/gripper"][t][:, 0]; x = ep[f"rot/{o}"][t][:, 0]
    a = math.degrees(math.atan2(g[1], g[0]) - math.atan2(x[1], x[0]))
    return a % 180.0


def normal_speed(demo_eps):
    v = np.concatenate([hand_speed(e) for e in demo_eps])
    moving = v[v > 1e-3]
    return float(np.median(moving)) if len(moving) else 1e-3


# ---------------------------------------------------------------- demo-only per-node statistics

def node_features(ep, s0, s1, desc, mask):
    t = max(s0, s1 - 1)
    f = {"length (steps)": s1 - s0, "still steps before the node ends": trailing_still(mask, s0, s1)}
    for o in desc["objects"]:
        f[f"hand heading relative to {o} at the end (deg)"] = heading(ep, t, o)
    return f


def entry_state(ep, s0, desc):
    out = {}
    for o in desc["objects"]:
        for k, v in quantities(ep, s0, o, desc).items():
            if "gripper opening" in k or k.endswith(" joint"):
                out.setdefault(k, v)
            else:
                out[k] = v
    return out


def demo_node_stats(demo_eps, labels, desc, normal=None):
    """per node: list of per-demo dicts {features, entry, still_runs, events}. `labels`: seed -> node per step."""
    normal = normal or normal_speed(demo_eps)
    per = collections.defaultdict(list)
    for e in demo_eps:
        lab = labels[e["seed"]][:len(e["pos/gripper"])]
        mask = still_mask(e, normal)
        evs = events_of(e, desc)
        seen = set()
        for nd, s0, s1 in NO.windows(lab):
            if nd in seen:
                continue                       # first visit of a node only
            seen.add(nd)
            runs, n = [], 0
            for t in range(s0, s1):            # still stretches of >= 5 steps inside the node
                n = n + 1 if mask[t] else 0
                if n == 5:
                    runs.append(t - 4)
            first = {}
            for t, kind, o, su in evs:
                if s0 <= t < s1 and (kind, o, su) not in first:
                    first[(kind, o, su)] = t
            per[nd].append({"seed": e["seed"], "s0": s0, "s1": s1, "features": node_features(e, s0, s1, desc, mask),
                            "entry": entry_state(e, s0, desc), "still_stretches": len(runs),
                            "events": first, "ep": e})
    return per, normal


# ---------------------------------------------------------------- modes (learnability risks)

def split_two(vals, circular=False, gap_min=0.0):
    """two clear groups in 1-D values, or None. Returns (lo_edge, hi_edge) of the gap that separates them
    (circular: the two largest gaps on the circle of 180 degrees)."""
    v = np.sort(np.asarray(vals, float)); n = len(v)
    if n < 20:
        return None
    if circular:
        gaps = np.r_[np.diff(v), v[0] + 180.0 - v[-1]]
        i, j = np.argsort(gaps)[-2:]                 # j: largest, i: second largest
        if gaps[i] < gap_min:
            return None
        a, b = sorted((i, j))
        size = b - a                                 # values a+1..b form one group (group A)
        if min(size, n - size) < MODE_SHARE * n:
            return None
        lo = (v[a] + v[a + 1]) / 2
        hi = (v[b] + v[b + 1]) / 2 if b < n - 1 else (v[b] + v[0] + 180.0) / 2
        return ("circular", float(lo), float(hi))
    gaps = np.diff(v); k = int(np.argmax(gaps))
    if gaps[k] < gap_min or min(k + 1, n - k - 1) < MODE_SHARE * n:
        return None
    return ("linear", float(v[k]), float(v[k + 1]))


def in_group_a(x, cut):
    """group A = the values below the gap (linear) or between the two gaps (circular)"""
    if cut[0] == "linear":
        return x <= (cut[1] + cut[2]) / 2
    _, lo, hi = cut
    return lo < x <= hi or lo < x + 180.0 <= hi


def code_modes(stats, order, policy_runs):
    """policy runs: node -> list of (features dict, success) for policy runs that end the node"""
    out = []
    for nd in order:
        demos = stats.get(nd, [])
        if len(demos) < 20:
            continue
        found = []
        for fname in demos[0]["features"]:
            kind = "heading" if fname.startswith("hand heading") else "length" if fname.startswith("length") else "still"
            vals = [d["features"][fname] for d in demos]
            cut = split_two(vals, circular=(kind == "heading"), gap_min=MODE_GAP[kind])
            if cut is None:
                continue
            groups = []
            for name, pick in (("A", True), ("B", False)):
                ds = [d for d in demos if in_group_a(d["features"][fname], cut) == pick]
                xs = [d["features"][fname] for d in ds]
                st = [s for f, s in policy_runs.get(nd, []) if fname in f and in_group_a(f[fname], cut) == pick]
                groups.append({"group": name, "demo_share": len(ds) / len(demos),
                               "value_p10": float(np.percentile(xs, 10)), "value_p90": float(np.percentile(xs, 90)),
                               "length_median": float(np.median([d["features"]["length (steps)"] for d in ds])),
                               "still_end_median": float(np.median([d["features"]["still steps before the node ends"] for d in ds])),
                               "policy_runs": len(st), "policy_runs_failed": sum(1 for s in st if not s)})
            ids = frozenset(d["seed"] for d in demos if in_group_a(d["features"][fname], cut))
            if any(min(len(ids ^ f["_ids"]), len(demos) - len(ids ^ f["_ids"])) < 0.1 * len(demos) for f in found):
                continue                               # same split as a feature already reported
            found.append({"node": nd, "feature": fname, "groups": groups, "_ids": ids})
        out += found[:MAX_MODES]
    for m in out:
        m.pop("_ids")
    return out


# ---------------------------------------------------------------- moments

def bins_for(vals, lo, w):
    """[(name, predicate)] by distance beyond the privileged code range [lo, lo + w]"""
    hi = lo + w
    out = lambda x: (lo - x) if x < lo else (x - hi) if x > hi else 0.0
    edges = [(None, 0.0), (0.0, w), (w, 3 * w), (3 * w, 9 * w), (9 * w, 27 * w), (27 * w, None)]
    res = []
    for k0, k1 in edges:
        sel = [(v, x) for v, x in vals if (out(x) == 0.0 if k0 is None else (out(x) > k0 and (k1 is None or out(x) <= k1)))]
        if sel:
            res.append({"bin": "inside" if k0 is None else [k0, k1], "runs": len(sel),
                        "failed": sum(1 for v, _ in sel if not v["success"]),
                        "below": sum(1 for _, x in sel if x < lo), "above": sum(1 for _, x in sel if x > hi)})
    return res, out


def tolerance_seen(bins):
    """how far beyond the privileged code's range the failure rate stays within NEAR of the in-range rate"""
    inside = next((b for b in bins if b["bin"] == "inside"), None)
    if inside is None or inside["runs"] < 5:
        return None
    base = inside["failed"] / inside["runs"]; tol = 0.0
    for b in bins:
        if b["bin"] == "inside":
            continue
        if b["runs"] < 5:
            break
        if b["failed"] / b["runs"] > base + NEAR:
            break
        tol = b["bin"][1] if b["bin"][1] is not None else float("inf")
    return tol


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--view", required=True); ap.add_argument("--out", required=True); ap.add_argument("--csv")
    a = ap.parse_args()
    V = a.view
    meta = json.load(open(f"{V}/node_view.json")); order = meta["order"]; desc = meta["describe"]
    attr = json.load(open(f"{V}/attr.json"))
    recs = {(r["group"], r["episode"]): r for r in attr["records"]}

    labels = NO.node_labels(f"{V}/demos/demo.hdf5")
    demo_eps = [e for e in NO.load(f"{V}/demo_tracks/*.hdf5") if e["seed"] in labels]
    th = ST.Thresholds(demo_eps, desc)
    stats, normal = demo_node_stats(demo_eps, labels, desc)

    # canonical moments: events the privileged code does in a node in >= CANON of the node's demos
    seen = collections.defaultdict(set); tq = collections.defaultdict(list); tep = collections.defaultdict(list)
    for nd, demos in stats.items():
        for d in demos:
            for (kind, o, su), t in d["events"].items():
                seen[(nd, kind, o, su)].add(d["seed"])
                tq[(nd, kind, o, su)].append(quantities(d["ep"], t, o, desc)); tep[(nd, kind, o, su)].append((d["ep"], t))
    canon = [k for k in seen if len(seen[k]) >= CANON * len(stats[k[0]])]

    # policy runs: moments, node-end features, last state
    runs, eps = {}, {}
    policy_feats = collections.defaultdict(list)
    for d in sorted(glob.glob(f"{V}/rollouts/*/")):
        s = os.path.basename(d.rstrip("/"))
        for e in NO.load(f"{d}shard_*.hdf5"):
            r = recs.get((s, f"ep_{e['seed']}"))
            if r is None:
                continue
            wins = node_windows(e["flags"], order)
            node_at = np.empty(len(e["pos/gripper"]), object)
            mask = still_mask(e, normal)
            for nd, s0, s1 in wins:
                node_at[s0:s1] = nd
                if s1 > s0 and s1 < len(e["pos/gripper"]):          # the run ended this node (moved on)
                    policy_feats[nd].append((node_features(e, s0, s1, desc, mask), r["success"]))
            first = {}
            for t, kind, o, su in events_of(e, desc):
                key = (node_at[t], kind, o, su)
                if key in canon and key not in first:
                    first[key] = t
            o_ = r.get("origin") or {}
            k = f"{s}/{e['id']}"
            runs[k] = {"seed": s, "episode": e["id"], "success": r["success"],
                       "start_node": o_.get("stage") if not r["success"] else "",
                       "ended": ST.ended(e, desc, th),
                       "moments": {key: quantities(e, t, key[2], desc) for key, t in first.items()},
                       "_t": first}
            eps[k] = e

    moments = []
    for key in canon:
        nd, kind, o, su = key
        T = tq[key]
        have = [v for v in runs.values() if key in v["moments"]]
        F = [v for v in have if not v["success"]]; S = [v for v in have if v["success"]]
        found = []
        for qn in T[0]:
            if len(F) < MIN_N or len(S) < MIN_N:
                continue
            tv = np.array([x[qn] for x in T]); lo, hi = np.percentile(tv, [5, 95])
            fv = np.array([v["moments"][key][qn] for v in F]); sv = np.array([v["moments"][key][qn] for v in S])
            score = auc(fv, sv)
            if score < MIN_AUC:
                continue
            u = unit(qn)
            if hi - lo < FLOOR.get(u, 0.0):
                mid = (lo + hi) / 2; lo, hi = mid - FLOOR[u] / 2, mid + FLOOR[u] / 2
                if tv.min() >= 0 and lo < 0:
                    lo, hi = 0.0, FLOOR[u]
            w = max(hi - lo, 1e-6)
            bins, beyond = bins_for([(v, v["moments"][key][qn]) for v in have], lo, w)
            spread = float(np.percentile([beyond(v["moments"][key][qn]) for v in have], 90))
            # approach profile: the same quantity k steps before the event
            prof = []
            for k in PROFILE:
                def at(ep, t):
                    return quantities(ep, max(0, t - k), o, desc)[qn]
                prof.append({"steps_before": k,
                             "demo": float(np.median([at(ep, t) for ep, t in tep[key]])),
                             "successful": float(np.median([at(eps[f"{v['seed']}/{v['episode']}"], v["_t"][key]) for v in S])),
                             "failed": float(np.median([at(eps[f"{v['seed']}/{v['episode']}"], v["_t"][key]) for v in F]))})
            found.append({"quantity": qn, "separation": score, "demo_p5": float(lo), "demo_p95": float(hi),
                          "demo_median": float(np.median(tv)), "success_median": float(np.median(sv)),
                          "failed_median": float(np.median(fv)), "bins": bins,
                          "tolerance_seen": tolerance_seen(bins), "policy_spread_p90": spread, "profile": prof})
        found.sort(key=lambda q: -q["separation"])
        not_reached = [v for v in runs.values() if key not in v["moments"]]
        moments.append({"node": nd, "event": label(kind, o, su), "demo_share": len(seen[key]) / len(stats[nd]),
                        "policy_runs_at_moment": len(have), "failed_at_moment": len(F),
                        "not_reached": len(not_reached), "not_reached_failed": sum(1 for v in not_reached if not v["success"]),
                        "quantities": found[:MAX_Q]})

    modes = code_modes(stats, order, policy_feats)

    if a.csv:
        qcols = sorted({f"{m['node']} | {m['event']} | {q['quantity']}" for m in moments for q in m["quantities"]})
        with open(a.csv, "w", newline="") as fh:
            wr = csv.writer(fh)
            wr.writerow(["seed", "episode", "success", "failure_start_node", "ended"] + qcols)
            for v in runs.values():
                row = [v["seed"], v["episode"], int(v["success"]), v["start_node"], v["ended"]]
                for c in qcols:
                    nd, ev, qn = c.split(" | ")
                    key = next((k for k in canon if k[0] == nd and label(*k[1:]) == ev), None)
                    row.append(round(v["moments"][key][qn], 2) if key and key in v["moments"] else "")
                wr.writerow(row)
    for v in runs.values():
        v.pop("_t")
        v["moments"] = {f"{k[0]} | {label(*k[1:])}": q for k, q in v["moments"].items()}
    json.dump({"moments": moments, "modes": modes, "runs": runs, "describe": desc, "order": order,
               "demo_normal_speed_mm": 1000 * normal},
              open(a.out, "w"), indent=1, default=float)
    print(f"{len(moments)} moments, {len(modes)} modes, {len(runs)} runs -> {a.out}")


if __name__ == "__main__":
    main()
