"""Map a policy origin to the closest labelled privileged code behaviour in the same stage."""
from __future__ import annotations

from collections import Counter

import numpy as np


def stage_labels(m, fit, task, s):
    """Return one placeholder label per privileged code frame; stages are not split into phases."""
    n = sum(len(fr) for e in fit for _, fr in [m.frames(e, task)] if fr is not None)
    return np.zeros(n, dtype=np.int8)


def ground(m, _stage_labels, e, task, t, _stage_unit=None):
    """Vote on the behaviour among the nearest privileged code frames from this same stage."""
    f, fr = m.frames(e, task)
    i = int(np.clip(t - fr[0], 0, len(fr) - 1)); z = (f[i] - m.mu) / m.sd
    d, idx = m.tree.query(z, k=min(80, len(m.Z)))
    idx = list(np.atleast_1d(idx)[:5])
    labs = [m.nodes[j] for j in idx if m.nodes[j] is not None]
    if not labs:
        return None, 0.0
    node, c = Counter(labs).most_common(1)[0]
    return node, c / len(idx)


def state_support_detail(m, e, task, t):
    """For a state-support deviation: how far out, and along which feature dimensions."""
    f, fr = m.frames(e, task)
    i = int(np.clip(t - fr[0], 0, len(fr) - 1)); z = (f[i] - m.mu) / m.sd
    d, idx = m.tree.query(z, k=5)
    diff = z - m.Z[np.atleast_1d(idx)].mean(0)
    top = np.argsort(-np.abs(diff))[:3]
    return {"magnitude": round(float(np.mean(d) / max(m.tau, 1e-6)), 2),
            "dims": [(m.names[j], round(float(diff[j]), 2)) for j in top]}
