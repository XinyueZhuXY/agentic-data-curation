"""Gripper-event segmentation: demonstrator steps for demos that have none (human demos: robomimic, LIBERO).

An episode is split where a gripper closes or opens (the gripper command, the action's gripper dimension, +1 = close),
ignoring flickers shorter than MIN_RUN steps. Single arm: approach_1, hold_1, approach_2, hold_2, ..., and the open
phase after the last hold is `retreat`. Two arms (14-D actions, grippers at 6 and 13): every combination is named by
both arms' states, e.g. `r0_hold_1+r1_free`. Agent-written privileged code keeps its own step names; this is only the
fallback when a demo has no step labels.
"""
from __future__ import annotations

import numpy as np

MIN_RUN = 3


def closed(cmd: np.ndarray) -> np.ndarray:
    """per step: gripper commanded closed, with runs shorter than MIN_RUN merged into their neighbours"""
    c = np.asarray(cmd) > 0
    if len(c) == 0:
        return c
    out = c.copy()
    i = 0
    while i < len(c):
        j = i
        while j < len(c) and c[j] == c[i]:
            j += 1
        if j - i < MIN_RUN and i > 0:
            out[i:j] = out[i - 1]
        i = j
    return out


def arm_labels(cmd: np.ndarray, prefix: str = "") -> list[str]:
    c = closed(cmd)
    labels, holds = [], 0
    for t in range(len(c)):
        if c[t]:
            if t == 0 or not c[t - 1]:
                holds += 1
            labels.append(f"{prefix}hold_{holds}")
        else:
            labels.append(f"{prefix}approach_{holds + 1}")
    # the open phase after the last hold
    if holds and not c[-1]:
        last = f"{prefix}approach_{holds + 1}"
        labels = [f"{prefix}retreat" if x == last else x for x in labels]
    return labels


def phases(actions: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """(step_index per frame, step_names) from an episode's actions"""
    a = np.asarray(actions)
    if a.shape[1] >= 14:      # two arms: robot0 gripper at 6, robot1 at 13
        l0 = arm_labels(a[:, 6], "r0_")
        l1 = arm_labels(a[:, 13], "r1_")
        lab = [f"{x}+{y}" for x, y in zip(l0, l1)]
    else:
        lab = arm_labels(a[:, -1])
    names = []
    for x in lab:
        if x not in names:
            names.append(x)
    return np.asarray([names.index(x) for x in lab], np.int16), names
