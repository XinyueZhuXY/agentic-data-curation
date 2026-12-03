#!/usr/bin/env python3
"""Learnability risks: things the privileged code itself does that policies may struggle to learn, per node, each
with what happened to the analysed policy runs. Task-agnostic; reads a node view (node_view.py), its
attr.json and steps.json. risks.json holds three kinds; the fourth, modes (the demos of a node split into two
clear groups, e.g. two grasp angles), is measured by facts.py (facts.json "modes").

  robot_contact     a robot part other than the fingers touches something in >= 2% of the node's demos;
                    policy runs that make that contact in the node vs the rest
  large_wrist_turn  2-30% of the node's demos turn the wrist far more than usual (> max(median + 30°,
                    2 x median)); policy runs that turn that much in the node vs the rest
  hesitation        privileged code hesitation: a part of the node where the hand moves at under 25% of the privileged code
                    program's normal moving speed for >= 5 steps, in >= 20% of the node's demos (not while the
                    gripper opens or closes, nor while the wrist turns: turning in place is a motion); notes whether
                    anything else changes meanwhile; failures whose closest privileged code behaviour is that part

  python -m <package>.risks --run RUN --view <node_view dir> --task <node task.json> [--contacts-cache P] --out risks.json
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import pickle
from importlib import import_module

import numpy as np

from . import steps as ST
from . import nodes as NO
from . import robot_contact as RC

RISK_SHARE, MAX_SHARE, MIN_POLICY_RUNS = 0.02, 0.30, 5
SLOW_FRAC, SLOW_LEN, PART_SHARE = 0.25, 5, 0.2


def node_windows(flags, order):
    """[(node, start, end)] from node-boundary stage_flags (as the attribution reads them)"""
    done = ST.done_at(flags)
    out, a = [], 0
    for k, nd in enumerate(order):
        b = done.get(k)
        if b is None:
            out.append((nd, a, len(flags))); break
        out.append((nd, a, b)); a = b
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--view", required=True); ap.add_argument("--task", required=True)
    ap.add_argument("--run", required=True, help="the failure analysis run directory (the Scene reads its sources.json)")
    ap.add_argument("--contacts-cache"); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    V = a.view
    meta = json.load(open(f"{V}/node_view.json")); order = meta["order"]
    attr = json.load(open(f"{V}/attr.json"))
    steps = json.load(open(f"{V}/steps.json")) if os.path.exists(f"{V}/steps.json") else None
    recs = {(r["group"], r["episode"]): r for r in attr["records"]}

    scene = import_module(f"{__package__}.scene").Scene(a.run)
    reader = RC.ContactReader(a.task, scene)
    cache_p = a.contacts_cache or f"{V}/contacts_cache.pkl"
    cache = pickle.load(open(cache_p, "rb")) if os.path.exists(cache_p) else {}
    n_cache = len(cache)

    def contacts(key, seed, states, fn):
        if key not in cache:
            cache[key] = fn(seed, states)
        return cache[key]

    # ---- privileged code, per node: contact shares and wrist turns (demos with recorded nodes)
    labels = NO.node_labels(f"{V}/demos/demo.hdf5")
    demo_eps = [e for e in NO.load(f"{V}/demo_tracks/*.hdf5") if e["seed"] in labels]
    tstates = NO.demo_states(f"{V}/demos/demo.hdf5", {e["seed"] for e in demo_eps})
    share = collections.defaultdict(collections.Counter); n_node = collections.Counter()
    wrist = collections.defaultdict(list)
    for e in demo_eps:
        lab = labels[e["seed"]][:len(e["pos/gripper"])]
        fr = contacts(("t", e["seed"]), e["seed"], tstates[e["seed"]], reader.demo) if e["seed"] in tstates else None
        for nd, s0, s1 in NO.windows(lab):
            n_node[nd] += 1
            wrist[nd].append(NO.measures(e, s0, s1, None)["wrist_rot"])
            if fr is not None:
                for p in set().union(*fr[s0:s1]):
                    share[nd][p] += 1

    # ---- policy runs: node windows as the attribution sees them, their contacts and wrist turns
    runs = {}
    for d in sorted(glob.glob(f"{V}/rollouts/*/")):
        s = os.path.basename(d.rstrip("/"))
        for e in NO.load(f"{d}shard_*.hdf5", with_states=True):
            r = recs.get((s, f"ep_{e['seed']}"))
            if r is None:
                continue
            fr = contacts((s, e["id"]), e["seed"], e["states"], reader.policy)
            wins = node_windows(e["flags"], order)
            runs[(s, e["id"])] = {"success": r["success"],
                                  "contacts": {nd: {f"{p[0]}~{p[1]}" for t in range(s0, min(s1, len(fr))) for p in fr[t]} for nd, s0, s1 in wins},
                                  "wrist": {nd: NO.measures(e, s0, s1, None)["wrist_rot"] for nd, s0, s1 in wins}}
    if len(cache) > n_cache:
        pickle.dump(cache, open(cache_p, "wb"))

    def consequence(pred):
        w = [v for v in runs.values() if pred(v)]; wo = [v for v in runs.values() if not pred(v)]
        fail = lambda xs: sum(1 for v in xs if not v["success"]) / max(1, len(xs))
        return {"policy_runs_with": len(w), "fail_with": fail(w), "policy_runs_without": len(wo), "fail_without": fail(wo)}

    risks = []
    for nd, ps in share.items():
        for (part, obj), n in ps.items():
            sh = n / n_node[nd]
            if part != "fingers" and sh >= RISK_SHARE:
                feat = f"{part}~{obj}"
                risks.append({"kind": "robot_contact", "node": nd, "part": part, "object": obj, "demo_share": sh,
                              **consequence(lambda v, nd=nd, feat=feat: feat in v["contacts"].get(nd, ()))})
    for nd, wr in wrist.items():
        wr = np.array(wr); med = float(np.median(wr)); lim = max(med + 30.0, 2 * med)
        sh = float((wr > lim).mean())
        if RISK_SHARE <= sh <= MAX_SHARE:
            risks.append({"kind": "large_wrist_turn", "node": nd, "threshold_deg": round(lim), "typical_deg": round(med),
                          "demo_share": sh, **consequence(lambda v, nd=nd, lim=lim: v["wrist"].get(nd, 0) > lim)})
    if steps:
        n_fail = sum(1 for v in runs.values() if not v["success"])
        normal = steps.get("moving_speed")
        for key, sp in steps["steps"].items():
            if sp["share"] < PART_SHARE:
                continue
            turn_n = steps.get("turning_speed")
            if turn_n and sp.get("turn_speed", 0.0) >= SLOW_FRAC * turn_n:
                continue                            # the wrist is turning: a motion, not a wait or a creep
            if json.loads(key)[5].startswith("gripper"):
                continue                            # the gripper is acting: not a wait or a creep
            if not (normal and sp.get("hand_speed", 1.0) < SLOW_FRAC * normal and sp["median_len"] >= SLOW_LEN):
                continue
            here = sum(1 for r in steps["runs"].values() if r["step"] == key)
            risks.append({"kind": "hesitation", "node": sp["stage"], "nothing_else_changes": bool(sp.get("timer_like")),
                          "part": sp["name"].split(" › ", 1)[-1], "wait": sp["median_len"], "wait_p90": sp["p90"],
                          "demo_share": sp["share"], "hand_speed_mm": 1000 * sp.get("hand_speed", 0.0),
                          "normal_speed_mm": 1000 * normal if normal else None,
                          "failures_here": here, "failures": n_fail})
    effect = lambda r: (r["fail_with"] - r["fail_without"]) if "fail_with" in r else r["failures_here"] / max(1, r["failures"])
    for r in risks:
        r["effect"] = effect(r)
    risks.sort(key=lambda r: -r["effect"])
    json.dump({"risks": risks, "demos_per_node": dict(n_node)}, open(a.out, "w"), indent=1, default=float)
    print(f"{len(risks)} learnability risks -> {a.out}")


if __name__ == "__main__":
    main()
