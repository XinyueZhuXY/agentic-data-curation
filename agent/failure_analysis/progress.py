"""Privileged code-derived normal execution per stage.

Each stage is the smallest progress unit. Timing, path quality and state support are measured over
its full interval; physical contact checks remain optional anchors inside the stage. No generic
approach/engage/complete sub-phases are inserted.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .features import localization_contract

JOINT_EPS, POS_EPS = 0.02, 0.005
PATH_FLOOR = 0.02   # m; minimum necessary travel in the path ratio


def stage_entity(task_path, stage):
    """The stage's task entity: first non-gripper subject/target of its semantic features."""
    sp = localization_contract(json.loads(Path(task_path).read_text()))["stages"][stage]
    for f in sp["features"]:
        for x in (f.get("subject"), f.get("target")):
            if x and x != "gripper":
                return x
    return None


def phase_boundaries(e, ent, a, b, r_approach):
    """Absolute end frames of the approach and engage phases inside [a, b] (None if never)."""
    P = e.tracks_raw["positions"]; S = e.tracks_raw["scalars"]
    g = P["gripper"][a:b + 1]
    eng = None
    if f"{ent}.joint" in S:
        j = S[f"{ent}.joint"][a:b + 1]; i = np.where(np.abs(j - j[0]) > JOINT_EPS)[0]
        eng = a + int(i[0]) if len(i) else None
    elif ent in P:
        p = P[ent][a:b + 1]; i = np.where(np.linalg.norm(p - p[0], axis=1) > POS_EPS)[0]
        eng = a + int(i[0]) if len(i) else None
    app = None
    if ent in P and r_approach is not None:
        dist = np.linalg.norm(g - P[ent][a:b + 1], axis=1); i = np.where(dist <= r_approach)[0]
        app = a + int(i[0]) if len(i) else None
    if eng is not None and (app is None or eng < app):
        app = eng
    return app, eng


def motion_stats(e, ent, a, t):
    """Path ratio and approach-retreat reversals of the hand toward the object over [a, t]."""
    P = e.tracks_raw["positions"]
    if ent not in P or t <= a + 2:
        return {"path_ratio": None, "reversals": None}
    g = P["gripper"][a:t + 1]; o = P[ent][a:t + 1]
    L = float(np.linalg.norm(np.diff(g, axis=0), axis=1).sum())
    # the necessary travel is the larger of reaching the entity and the hand's net displacement
    # over the window. The hand-to-entity distance alone is ~0 for stages that start with the entity
    # already in hand (lift, carry, place), so it cannot serve as the denominator there.
    D = max(float(np.linalg.norm(g[0] - o[0])), float(np.linalg.norm(g[-1] - g[0])), PATH_FLOOR)
    dist = np.linalg.norm(g - o, axis=1); cyc, mn = 0, dist[0]
    for x in dist:
        mn = min(mn, x)
        if x > mn + 0.02:
            cyc += 1; mn = x
    return {"path_ratio": round(L / D, 2), "reversals": int(cyc)}


class StageModel:
    """Demo-only duration and motion envelopes for each complete task stage."""

    def __init__(self, task_path, task, stages, fit, calib, test, cfg):
        self.cfg = cfg
        self.phases = tuple(cfg.phases)              # e.g. ("approach", "engage", "complete")
        self.stages = stages
        self.ent = {s: stage_entity(task_path, s) for s in stages}
        self.r_approach, self.tau, self.demo_stats, self.fa = {}, {}, {}, {}
        for s in stages:
            ent = self.ent[s]
            self.r_approach[s] = None
            iv = defaultdict(list); loc = {k: defaultdict(list) for k in self.phases}
            for e in fit + calib:
                ev = self.ends(e, s)
                for k, v in ev["dt"].items():
                    if v is not None:
                        iv[k].append(v)
                prev = ev["abs"]["start"]
                t_k = ev["abs"]["stage"]
                if t_k is not None and prev is not None:
                    le = motion_stats(e, ent, prev, t_k)
                    if le["path_ratio"] is not None:
                        loc["stage"]["path_ratio"].append(le["path_ratio"])
                        loc["stage"]["reversals"].append(le["reversals"])
            self.tau[s] = {k: (lambda q: q + max(5.0, 0.1 * q))(float(np.quantile(v, 1 - cfg.alpha))) for k, v in iv.items() if v}
            if not cfg.legacy_stall:   # non-completion from the total-duration envelope
                tots = [e.done_at[s] - e.stage_window(s)[0] for e in fit + calib if s in e.done_at]
                if tots:
                    self.tau[s]["total"] = (lambda q: q + max(5.0, 0.1 * q))(float(np.quantile(tots, 1 - cfg.alpha)))
            st = lambda L: {"path_ratio_p50": float(np.median(L["path_ratio"])) if L["path_ratio"] else None,
                            "path_ratio_p98": float(np.percentile(L["path_ratio"], 98)) if L["path_ratio"] else None,
                            "reversal_share": float(np.mean([x >= 1 for x in L["reversals"]])) if L["reversals"] else None,
                            "reversals_p98": float(np.percentile(L["reversals"], 98)) if L["reversals"] else None}
            self.demo_stats[s] = {"dt_p50": {k: float(np.median(v)) for k, v in iv.items() if v},
                               "dt_cv": {k: float(np.std(v) / max(np.mean(v), 1)) for k, v in iv.items() if v},
                               "interval": {k: st(loc[k]) for k in self.phases}}
            self.fa[s] = float(np.mean([bool(self.late(e, s)) for e in test])) if test else None

    def ends(self, e, s):
        """Absolute stage end and full-stage duration for one run."""
        a, b = e.stage_window(s)
        ab = {"start": a, "stage": e.done_at.get(s)}
        dt = {"stage": None if ab["stage"] is None else ab["stage"] - a}
        return {"abs": ab, "dt": dt}

    def late(self, e, s):
        """Return the stage if its full duration exceeds the privileged code envelope."""
        tau = self.tau.get(s, {}); ev = self.ends(e, s)
        prev = ev["abs"]["start"]
        for k in self.phases:
            if k not in tau or prev is None:
                return None
            t_k = ev["abs"][k]
            due = prev + int(np.ceil(tau[k]))
            if (t_k is None and e.T - 1 > due) or (t_k is not None and t_k > due):
                return (k, due, None if t_k is None else t_k - prev)
            if t_k is None:
                return None
            prev = t_k
        return None

    def phase(self, e, s, t):
        """Index of the phase frame t falls in."""
        return 0

    def phase_start(self, e, s, k):
        """The stage check starts at the stage boundary."""
        ev = self.ends(e, s)["abs"]
        return ev["start"]


# Alias for callers that import the name PhaseModel.
PhaseModel = StageModel
