"""Privileged code reference models: "normal" is defined by successful privileged code executions only.

Three references, all learned from the privileged code's own demos:
  StateSupportModel  per stage, a kNN model over the stage's task-relevant state features
                     (privileged-code-supported state distribution + an out-of-support threshold);
  joint_ranges       the range each articulated joint moves through during each stage;
  behaviour_homes    which task stage each privileged code behaviour (graph node / code skill) completes,
                     so policy failures can be reported against the stage that behaviour achieves.
"""
from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np
from scipy.spatial import cKDTree

from .features import compile_stage_features

P = 5          # persistence (frames)
K = 5          # neighbours


def roll_min(x: np.ndarray, p: int = P) -> np.ndarray:
    if len(x) < p:
        return np.full(len(x), x.min() if len(x) else 0.0)
    out = np.array([x[i:i + p].min() for i in range(len(x) - p + 1)])
    return np.r_[out, np.full(p - 1, out[-1])]


def group_of(name: str) -> str:
    return name.split(".")[0]


def stage_features(e, task, stage):
    """Compiled stage features of one episode, cached on the episode (pure function of both)."""
    if stage not in e._features:
        e._features[stage] = compile_stage_features(task, e.tracks(), stage)
    return e._features[stage]


class StateSupportModel:
    """Privileged code-supported state distribution of one stage (kNN over normalised stage features)."""

    def __init__(self, stage, fit, calib, test, task, labels, alpha):
        self.stage = stage
        self.prev = None
        self._names = None
        self._floors = None
        rows, nlab = [], []
        for e in fit:
            f, frames = self.frames(e, task)
            if f is None:
                continue
            rows.append(f)
            nd = labels.get(e.seed)
            for t in frames:
                if nd is not None and t < len(nd[0]) and nd[0][t] >= 0:
                    nlab.append(nd[1][nd[0][t]])
                else:
                    nlab.append(None)
        X = np.concatenate(rows)
        self.names = self._names
        self.mu = X.mean(0)
        self.sd = np.maximum(X.std(0), np.maximum(self._floors, 1e-6))
        self.Z = (X - self.mu) / self.sd
        self.tree = cKDTree(self.Z)
        self.nodes = nlab
        durs = [e.done_at[stage] - (e.done_at[self.prev] if self.prev else 0) for e in fit + calib if stage in e.done_at]
        self.max_dur = max(durs) if durs else 10 ** 9
        st, ms = [], []
        for e in calib:
            d, ok = self.dist(e, task)
            if d is None:
                continue
            st.append(roll_min(d).max()); ms.append(d[-1] if ok else 0.0)
        self.tau = float(np.quantile(st, 1 - alpha)) if st else np.inf
        self.tau_m = float(np.quantile(ms, 1 - alpha)) if ms else np.inf
        fa = []
        for e in test:
            d, ok = self.dist(e, task)
            if d is None:
                continue
            fa.append(bool(roll_min(d).max() > self.tau or (ok and d[-1] > self.tau_m)))
        self.test_fa = float(np.mean(fa)) if fa else None

    def frames(self, e, task):
        stages = e.stages
        k = stages.index(self.stage)
        self.prev = stages[k - 1] if k else None
        if self.prev and self.prev not in e.done_at:
            return None, None
        a = e.done_at[self.prev] if self.prev else 0
        b = e.done_at.get(self.stage, e.T - 1)
        c = stage_features(e, task, self.stage)
        if self._names is None:
            self._names = c.names
            self._floors = np.asarray(c.scale_floors, float)
        fr = np.arange(a, b + 1)
        return c.values[fr], fr

    def dist(self, e, task):
        f, fr = self.frames(e, task)
        if f is None or len(f) == 0:
            return None, False
        z = (f - self.mu) / self.sd
        d, _ = self.tree.query(z, k=min(K, len(self.Z)))
        return d.mean(1), self.stage in e.done_at

    def explain(self, e, task, t_abs):
        """At one frame: the feature group furthest out of support + the nearest privileged code behaviour."""
        f, fr = self.frames(e, task)
        i = int(np.clip(t_abs - fr[0], 0, len(fr) - 1))
        z = (f[i] - self.mu) / self.sd
        d, idx = self.tree.query(z, k=min(K, len(self.Z)))
        delta = (self.Z[idx] - z) ** 2
        per = defaultdict(float)
        for n, v in zip(self._names, delta.mean(0)):
            per[group_of(n)] += float(v)
        top = max(per.items(), key=lambda kv: kv[1])[0] if per else None
        labs = [self.nodes[j] for j in np.atleast_1d(idx) if self.nodes[j] is not None]
        if labs:
            node, cnt = Counter(labs).most_common(1)[0]
            conf = cnt / len(np.atleast_1d(idx))
        else:
            node, conf = None, 0.0
        return top, node, conf


def joint_ranges(fit, stages):
    """Privileged code range of each articulated joint during each stage window."""
    rng = defaultdict(lambda: [np.inf, -np.inf])
    for e in fit:
        prev = 0
        for s in stages:
            end = e.done_at.get(s)
            if end is None:
                break
            for name, v in e.tracks_raw["scalars"].items():
                if not name.endswith(".joint"):
                    continue
                seg = v[prev:end + 1]
                r = rng[(s, name)]
                r[0] = min(r[0], float(np.percentile(seg, 0.5))); r[1] = max(r[1], float(np.percentile(seg, 99.5)))
            prev = end
    return {k: tuple(v) for k, v in rng.items()}


def behaviour_homes(fit, labels, stages):
    """behaviour -> the stage it most often completes in the demos (frame share as fallback)."""
    ach, frames = defaultdict(Counter), defaultdict(Counter)
    for e in fit:
        nd = labels.get(e.seed)
        if nd is None:
            continue
        ni, names = nd
        prev = 0
        for s in stages:
            end = e.done_at.get(s)
            if end is None:
                break
            for t in range(prev, min(end + 1, len(ni))):
                if ni[t] >= 0:
                    frames[names[ni[t]]][s] += 1
            if end < len(ni) and ni[end] >= 0:
                ach[names[ni[end]]][s] += 1
            prev = end + 1
    home = {}
    for n in frames:
        if ach[n]:
            best = max(ach[n].values())
            home[n] = min((s for s, c in ach[n].items() if c == best), key=stages.index)
        else:
            home[n] = frames[n].most_common(1)[0][0]
    return home


def recovered_in_support(e, models, task, stages, s):
    """Report-only: back inside the kNN envelope at a later completed stage's milestone."""
    for s2 in stages[stages.index(s) + 1:]:
        if s2 not in e.done_at:
            return False
        d, ok = models[s2].dist(e, task)
        if d is not None and ok and d[-1] <= models[s2].tau_m:
            return True
    return False
