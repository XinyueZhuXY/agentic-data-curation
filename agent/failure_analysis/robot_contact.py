"""Unusual robot contact: the robot touches something the privileged code rarely touches in that stage.

Contacts are recomputed from recorded simulator states (set the state, ``forward``, read the
contact list), so no new recording is needed. Every contact between a robot geom and a non-robot
geom becomes a (robot part, object) pair:
  robot part  "fingers" (finger geoms), "hand" (other gripper bodies) or "arm (<link>)" (arm bodies),
              found from the model's body tree (the robot is every body sharing the fingers' root);
  object      the task's entity name when the geom belongs to one, else the model name of the
              geom's top-level body.
Routine contacts are the pairs the privileged code makes in a stage in at least RARE of its demos (e.g. the
fingers on the object it carries). A policy pair the privileged code makes less often (or never), lasting
MIN_FRAMES frames, is a deviation at its first frame; like every deviation it then goes through the
benign test, which keeps it only if failed runs show it clearly more often than successful runs.
(Rarely, not never: privileged code can hit the same obstacle in some demos and get past it on a timer.)
"""
from __future__ import annotations

import json
from pathlib import Path

import h5py

from .scene_base import BODY

RARE = 0.5
MIN_FRAMES = 3


def clean(name):
    """model body name -> readable object name (drop the '_main' suffix model objects carry)"""
    n = name[:-5] if name.endswith("_main") else name
    return n.replace("_", " ").lower()


class ContactReader:
    def __init__(self, task_path, scene):
        self.task = json.loads(Path(task_path).read_text())
        self.scene = scene
        self.generation = None

    def _resolve(self):
        from .tracks import TrackExtractor
        sc = self.scene
        m = sc.model
        ex = TrackExtractor(self.task, sc)
        ent = {g: n for n, gs in ex.geoms.items() for g in gs}
        self.part = sc.robot_parts()
        self.obj = {}
        for g in range(m.ngeom):
            if g not in self.part:
                body = m.geom_bodyid[g]
                r = m.body_rootid[body]
                self.obj[g] = ent.get(g) or clean(sc.name(BODY, r if r != 0 else body) or "world")
        self.generation = sc.generation

    def episode(self, kind, seed, states):
        """per-frame set of (robot part, object) pairs of one recorded episode"""
        sc = self.scene
        sc.open(kind, seed)
        if self.generation != sc.generation:
            self._resolve()
        out = []
        for s in states:
            sc.set_state(s)
            fr = set()
            for g1, g2 in sc.contacts():
                if g1 in self.part and g2 in self.obj:
                    fr.add((self.part[g1], self.obj[g2]))
                elif g2 in self.part and g1 in self.obj:
                    fr.add((self.part[g2], self.obj[g1]))
            out.append(fr)
        return out

    def policy(self, seed, states):
        return self.episode("policy", seed, states)

    def demo(self, seed, states):
        return self.episode("demo", seed, states)


def demo_norms(reader, demo_file, demo_eps, stages):
    """stage -> {pair: share of demos making that contact in the stage}"""
    states = {}
    with h5py.File(demo_file, "r") as f:
        for k in f["data"]:
            g = f["data"][k]
            states[int(g.attrs["seed"])] = g
        counts = {s: {} for s in stages}
        n = 0
        for e in demo_eps:
            if e.seed not in states:
                continue
            fr = reader.demo(e.seed, states[e.seed]["states"][()])
            n += 1
            for s in stages:
                if s not in e.done_at:
                    continue
                a, b = e.stage_window(s)
                for p in set().union(*fr[a:b + 1]):
                    counts[s][p] = counts[s].get(p, 0) + 1
    return {s: {p: c / max(1, n) for p, c in cs.items()} for s, cs in counts.items()}, n


def detect(e, states, reader, norms, stages):
    """one deviation per (stage, unexpected pair), at the first frame of a run of MIN_FRAMES"""
    if states is None:
        return []
    fr = reader.policy(e.seed, states)
    out = []
    for s in stages:
        if stages.index(s) > len(e.done_at):
            break
        a, b = e.stage_window(s)
        seen = {}
        for t in range(a, min(b, len(fr) - 1) + 1):
            for p in fr[t]:
                if norms.get(s, {}).get(p, 0.0) >= RARE or p in seen:
                    continue
                if all(p in fr[u] for u in range(t, min(t + MIN_FRAMES, len(fr)))):
                    seen[p] = t
        for (part, obj), t in sorted(seen.items(), key=lambda x: x[1]):
            feat = f"{part}~{obj}"
            out.append({"stage": s, "kind": "unexpected_contact", "feature": feat,
                        "key": f"{s}|unexpected_contact|{feat}", "frame": int(t), "node": None, "conf": 0.0,
                        "recovered": False,
                        "detail": {"robot_part": part, "object": obj,
                                   "demo_share": round(norms.get(s, {}).get((part, obj), 0.0), 4)}})
    return out
