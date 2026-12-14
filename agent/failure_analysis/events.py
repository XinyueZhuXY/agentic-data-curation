#!/usr/bin/env python3
"""Precise moments (used by facts.py): what the hand and objects look like at the events that decide a step.

Events (from the tracks' generic signals, any task):
  grasp    <object>.held turns on
  release  <object>.held turns off
  touch    <object>.supported.<surface> turns on while the object is (or was within 5 steps) held
An event counts for a node when the privileged code does it there in >= 50% of the node's demos. At each such moment,
candidate quantities: hand-<object> offset (sideways, vertical), <object> tilt, <object>-<goal> offset
(sideways, vertical), gripper opening, articulated joints.
"""
from __future__ import annotations


import numpy as np


CANON = 0.5          # an event belongs to a node when the privileged code does it there in >= 50% of the node's demos
HELD_LAG = 5         # a touch counts as "while held" if the object was held within this many steps
MIN_N = 10           # at least this many failed and successful policy runs at a moment to compare them
MAX_Q = 2            # quantities reported per moment
MIN_AUC = 0.65       # a quantity is reported only if it separates failed from successful runs at least this well
FLOOR = {"mm": 2.0, "deg": 2.0, "%": 2.0}   # smallest bin width per unit (a near-constant privileged code value must not make bins tiny)


def auc(f, s):
    """probability that a failed run's value lies further from the successful runs' median than a successful
    run's own value (rank-based, unit-free; 0.5 = no separation)"""
    m = np.median(s)
    a, b = np.abs(np.asarray(f) - m), np.abs(np.asarray(s) - m)
    greater = (a[:, None] > b[None, :]).mean(); ties = (a[:, None] == b[None, :]).mean()
    return float(greater + 0.5 * ties)


def events_of(ep, desc):
    """[(frame, kind, object, surface)] in time order"""
    out = []
    for o in desc["objects"]:
        h = ep.get(f"booleans/{o}.held")
        if h is None:
            continue
        h = h.astype(bool)
        for t in np.where(h[1:] & ~h[:-1])[0] + 1:
            out.append((int(t), "grasp", o, ""))
        for t in np.where(~h[1:] & h[:-1])[0] + 1:
            out.append((int(t), "release", o, ""))
        for s in desc["surfaces"]:
            b = ep.get(f"booleans/{o}.supported.{s}")
            if b is None or s == o:
                continue
            b = b.astype(bool)
            for t in np.where(b[1:] & ~b[:-1])[0] + 1:
                if h[max(0, t - HELD_LAG):t + 1].any():
                    out.append((int(t), "touch", o, s))
    return sorted(out)


def quantities(ep, t, o, desc):
    """candidate physical quantities at frame t for object o (mm / degrees)"""
    q = {}
    g = ep["pos/gripper"][t].astype(float); x = ep[f"pos/{o}"][t].astype(float)
    d = g - x
    q[f"hand–{o} offset, sideways (mm)"] = 1000 * float(np.hypot(d[0], d[1]))
    q[f"hand–{o} offset, vertical (mm)"] = 1000 * float(d[2])
    ax = ep[f"rot/{o}"][t][:, desc["objects"][o]["up_axis"]]
    q[f"{o} tilt from upright (deg)"] = float(np.degrees(np.arccos(min(1.0, abs(float(ax[2]))))))
    goal = desc.get("goal")
    if goal and f"pos/{goal}" in ep and goal != o:
        e = x - ep[f"pos/{goal}"][t].astype(float)
        q[f"{o}–{goal} offset, sideways (mm)"] = 1000 * float(np.hypot(e[0], e[1]))
        q[f"{o}–{goal} offset, vertical (mm)"] = 1000 * float(e[2])
    q[f"gripper opening ({desc.get('opening_unit', 'mm')})"] = float(ep["scalars/gripper.opening"][t])
    for j in desc.get("joints", []):
        if f"scalars/{j}.joint" in ep:
            q[f"{j} joint"] = float(ep[f"scalars/{j}.joint"][t])
    return q


def label(kind, o, s):
    return {"grasp": f"{o} grasped", "release": f"{o} released", "touch": f"held {o} first touches {s}"}[kind]
