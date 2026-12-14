"""Interaction detectors: each one anchors to its own task-relevant moment.

  contact pose      at the hand's FIRST CONTACT with the stage's task entity: the hand pose relative
                    to the touched body (yaw mod 180, tilt) against the demo-only envelope;
  placement offset  at the held object's FIRST CONTACT with its target: the horizontal offset of
                    object from target against the demo-only envelope.
Both replay recorded simulator states to find the contact; both envelopes come from the same
demos (1-alpha quantile, with sensible minimums).
"""
from __future__ import annotations

import json
from collections import Counter

import h5py
import numpy as np

from .features import localization_contract
from .scene_base import BODY, GEOM


def wrap90(a):
    return (np.asarray(a) + 90.0) % 180.0 - 90.0


def axial_mean(y):
    return float(np.degrees(np.angle(np.mean(np.exp(1j * np.radians(2 * np.asarray(y)))))) / 2)


class ContactPoseReader:
    """First hand contact with the stage's task entity, and the hand pose at that contact."""

    def __init__(self, task, scene, stage):
        self.task, self.scene, self.stage = task, scene, stage
        scene.open_any()
        self._resolve()

    def _resolve(self):
        sc = self.scene; m = sc.model
        gn = lambda g: sc.name(GEOM, g)
        spec = localization_contract(self.task)["stages"][self.stage]
        ents = {x for f in spec["features"] for x in (f.get("subject"), f.get("target")) if x and x != "gripper"}
        se = self.task.get("semantic_entities", {})
        prefixes = [se[x].get("geom_prefix") for x in ents if x in se and se[x].get("geom_prefix")]
        single = {se[x]["geom"] for x in ents if x in se and se[x].get("geom")}
        body_names = set(sc.names(BODY, m.nbody))
        roots = {m.body(b).id for x in ents if x in se and not se[x].get("geom_prefix")
                 for b in (se[x].get("bodies") or ([se[x]["body"]] if se[x].get("body") else [])) if b in body_names}

        def in_tree(b):
            while b > 0:
                if b in roots:
                    return True
                b = m.body_parentid[b]
            return False
        self.obj = {g for g in range(m.ngeom) if any(gn(g).startswith(p) for p in prefixes) or gn(g) in single
                    or (roots and in_tree(m.geom_bodyid[g]))}
        self.fing = sc.left_finger_geoms | sc.right_finger_geoms
        self.site = sc.grip_site()
        self.generation = sc.generation

    def contact(self, kind, seed, states, a, b):
        sc = self.scene
        sc.open(kind, seed)
        if self.generation != sc.generation:
            self._resolve()
        for t in range(a, min(b + 1, len(states))):
            sc.set_state(states[t])
            for g1, g2 in sc.contacts():
                g = g2 if (g1 in self.fing and g2 in self.obj) else (g1 if (g2 in self.fing and g1 in self.obj) else None)
                if g is not None:
                    return t, int(sc.model.geom_bodyid[g])
        return None, None

    def pose(self, state, body):
        """hand yaw relative to the touched body (mod 180) and tilt from pointing down, in the episode opened last"""
        sc = self.scene
        sc.set_state(state)
        R = sc.data.site_xmat[self.site].reshape(3, 3); O = sc.data.xmat[body].reshape(3, 3)
        yaw = lambda v: np.degrees(np.arctan2(v[1], v[0]))
        return float(wrap90(yaw(R[:, 0]) - yaw(O[:, 0]))), float(np.degrees(np.arccos(np.clip(-R[2, 2], -1, 1))))


class PlacementReader:
    """First contact between a stage's held object and its target (all geoms of the target subtree)."""

    def __init__(self, task, scene, stage):
        self.task, self.scene, self.stage = task, scene, stage
        se = task.get("semantic_entities", {})
        self.pair = None
        for f in localization_contract(task)["stages"][stage]["features"]:
            sb, tg = f.get("subject"), f.get("target")
            if sb and tg and "gripper" not in (sb, tg) and sb in se and tg in se:
                self.pair = (sb, tg); break
        self.sub = self.tgt = set()
        if self.pair:
            scene.open_any()
            self._resolve()

    def _resolve(self):
        sc = self.scene; m = sc.model; se = self.task.get("semantic_entities", {})
        gn = lambda g: sc.name(GEOM, g)
        body_names = set(sc.names(BODY, m.nbody))

        def geoms_of(ent, subtree):
            e = se[ent]; out = set()
            if e.get("geom_prefix"): out |= {g for g in range(m.ngeom) if gn(g).startswith(e["geom_prefix"])}
            if e.get("geom"): out |= {g for g in range(m.ngeom) if gn(g) == e["geom"]}
            roots = {m.body(b).id for b in (e.get("bodies") or ([e["body"]] if e.get("body") else [])) if b in body_names}
            if subtree and e.get("geom"):
                roots |= {int(m.geom_bodyid[g]) for g in out}
            if roots:
                def in_tree(b):
                    while b > 0:
                        if b in roots: return True
                        b = m.body_parentid[b]
                    return False
                out |= {g for g in range(m.ngeom) if in_tree(m.geom_bodyid[g])}
            return out
        self.sub = geoms_of(self.pair[0], False); self.tgt = geoms_of(self.pair[1], True) - self.sub
        self.generation = sc.generation

    def first_contact(self, kind, seed, states, a, b, stride=2):
        if not self.pair or not self.sub or not self.tgt:
            return None
        sc = self.scene
        sc.open(kind, seed)
        if self.generation != sc.generation:
            self._resolve()
        for t in range(a, min(b + 1, len(states)), stride):
            sc.set_state(states[t])
            for g1, g2 in sc.contacts():
                if (g1 in self.sub and g2 in self.tgt) or (g2 in self.sub and g1 in self.tgt):
                    return t
        return None


def offset_at(e, pair, t):
    P = e.tracks_raw["positions"]
    if pair[0] not in P or pair[1] not in P or t is None or t >= len(P[pair[0]]):
        return None
    return float(np.linalg.norm(P[pair[0]][t][:2] - P[pair[1]][t][:2]))


def contact_pose_envelopes(task, scene, demo_states_file, stages, fit, calib, test, labels, alpha):
    """Privileged code envelope of the hand pose at first contact, per stage, plus the contacting behaviour (from the
    privileged code reference set: fit+calib episodes, sustained stage windows, behaviour labels by seed)."""
    readers, env = {}, {}
    for s in stages:
        try:
            pr = ContactPoseReader(task, scene, s)
        except StopIteration:
            continue
        if pr.obj:
            readers[s] = pr
    with h5py.File(demo_states_file, "r") as h:
        grp = h["data"]
        bys = {int(grp[k].attrs["seed"]): k for k in grp if "states" in grp[k]}
        rows, tnodes = {(s, part): [] for s in readers for part in ("fit", "test")}, {s: Counter() for s in readers}
        for part, eps in (("fit", fit + calib), ("test", test)):
            for e in eps:   # all stages of an episode together: each episode can have its own model to load
                k = bys.get(e.seed)
                if k is None:
                    continue
                st = grp[k]["states"][()]
                nd = labels.get(e.seed)
                for s, pr in readers.items():
                    a0, b0 = e.stage_window(s)
                    t, body = pr.contact("demo", e.seed, st, a0, b0)
                    rows[s, part].append(None if t is None else pr.pose(st[t], body))
                    if t is not None and nd is not None and t < len(nd[0]) and nd[0][t] >= 0:
                        tnodes[s][nd[1][nd[0][t]]] += 1
        for s in readers:
            rows_s, trows, tnode = rows[s, "fit"], rows[s, "test"], tnodes[s]
            fitc = [r for r in rows_s if r]; tst = [r for r in trows if r]
            if len(fitc) < 0.5 * max(len(rows_s), 1):
                continue
            my, mt = axial_mean([r[0] for r in fitc]), float(np.median([r[1] for r in fitc]))
            dy = np.abs(wrap90(np.array([r[0] for r in fitc]) - my)); dt = np.abs(np.array([r[1] for r in fitc]) - mt)
            ty, tt = max(float(np.quantile(dy, 1 - alpha)), 5.0), max(float(np.quantile(dt, 1 - alpha)), 5.0)
            fa = float(np.mean([abs(wrap90(r[0] - my)) > ty or abs(r[1] - mt) > tt for r in tst])) if tst else None
            env[s] = {"yaw_median": my, "tilt_median": mt, "tau_yaw": ty, "tau_tilt": tt, "test_false_alarm": fa,
                      "behaviour": tnode.most_common(1)[0][0] if tnode else None}
    return readers, env


def placement_envelopes(task, scene, demo_states_file, stages, fit_calib, cfg):
    """Privileged code envelope of the held object's offset from its target at first contact, per stage."""
    place = {}
    readers = {s: PlacementReader(task, scene, s) for s in stages}
    readers = {s: pr for s, pr in readers.items() if pr.pair and pr.sub and pr.tgt}
    offsets = {s: [] for s in readers}
    with h5py.File(demo_states_file, "r") as h:
        grp = h["data"]; keys = sorted(grp, key=lambda k: int(k.split("_")[1]))[:260]
        bys = {int(grp[k].attrs["seed"]) if "seed" in grp[k].attrs else int(json.loads(grp[k].attrs.get("outcome", "{}")).get("seed", -1)): k for k in keys}
        for e in fit_calib:   # all stages of an episode together, as above
            k = bys.get(e.seed)
            if k is None:
                continue
            st = grp[k]["states"][()]
            for s, pr in readers.items():
                a0, b0 = e.stage_window(s)
                t0 = pr.first_contact("demo", e.seed, st, a0, b0, cfg.placement_stride)
                off = offset_at(e, pr.pair, t0)
                if off is not None:
                    offsets[s].append(off)
    for s, pr in readers.items():
        vals = offsets[s]
        if len(vals) < 20:
            continue
        tau = max(float(np.quantile(vals, 1 - cfg.alpha)), 0.001)
        place[s] = {"reader": pr, "tau": tau, "demo_p50": float(np.median(vals)), "demo_p98": float(np.quantile(vals, 0.98)),
                    "pair": pr.pair, "n_demo": len(vals)}
    return place
