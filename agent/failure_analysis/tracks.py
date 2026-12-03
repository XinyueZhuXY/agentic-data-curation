"""Per-frame physical tracks of recorded episodes, read from the simulator through the task's Scene.

Per frame, from ``task["semantic_entities"]`` and the contact list (one extractor for every task):
  positions/rotations  every entity with a body/site/geom frame;
  scalars              ``<entity>.joint`` for entities with a joint, ``gripper.opening`` (mm);
  booleans             ``<entity>.left_contact`` / ``.right_contact`` / ``.held`` (both fingers; two-arm scenes
                       also ``.held_by.<hand>``) and
                       ``<entity>.supported.<support entity>``;
  joints               the arm joints, and their smallest distance to a limit (joint_margin).
Recorded states are replayed (set the state, forward, read), so nothing new has to be recorded.

An entity names its frame with "frame" (a site or body) or "body", its geoms with "geom", "geom_prefix" or
"bodies" (every geom of those bodies; default: the geoms of "body"), and an articulation with "joint".

  python -m <package>.tracks --run RUN --task task.json --kind demo|policy --src FILE --out FILE [--max N]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from .scene_base import BODY, GEOM, SITE

SUPPORT_ROLES = {"support_surface", "placement_target", "support_target", "articulated_container"}


class TrackExtractor:
    def __init__(self, task: dict[str, Any], scene: Any):
        self.scene = scene
        self.entities = task.get("semantic_entities") or {}
        self.generation = None
        self.resolve()

    def resolve(self) -> None:
        """Map entity names to model ids (again whenever the scene loads a new model)."""
        sc = self.scene
        m = sc.model
        self.generation = sc.generation
        geom_names = sc.names(GEOM, m.ngeom)
        site_names = {n: i for i, n in enumerate(sc.names(SITE, m.nsite)) if n}
        body_names = {n: i for i, n in enumerate(sc.names(BODY, m.nbody)) if n}
        self.frame: dict[str, tuple[str, int]] = {}
        self.geoms: dict[str, set[int]] = {}
        self.joint_addr: dict[str, int] = {}
        for name, e in self.entities.items():
            ref = e.get("frame") or e.get("body")
            if ref in site_names:
                self.frame[name] = ("site", site_names[ref])
            elif ref in body_names:
                self.frame[name] = ("body", body_names[ref])
            elif ref in geom_names:
                self.frame[name] = ("geom", geom_names.index(ref))
            elif e.get("geom") and e["geom"] in geom_names:
                self.frame[name] = ("geom", geom_names.index(e["geom"]))
            ids: set[int] = set()
            if e.get("geom_prefix"):
                ids |= {i for i, g in enumerate(geom_names) if g.startswith(e["geom_prefix"])}
            if e.get("geom"):
                ids |= {i for i, g in enumerate(geom_names) if g == e["geom"]}
            bodies = [body_names[b] for b in e.get("bodies", []) if b in body_names]
            if not ids and not bodies and e.get("body") in body_names:
                bodies = [body_names[e["body"]]]
            ids |= {i for i in range(m.ngeom) if m.geom_bodyid[i] in bodies}
            if ids:
                self.geoms[name] = ids
            if e.get("joint"):
                self.joint_addr[name] = int(m.jnt_qposadr[m.joint(e["joint"]).id])
        self.left, self.right = sc.left_finger_geoms, sc.right_finger_geoms
        self.arm_qpos, self.finger_qpos = list(sc.arm_qpos), list(sc.finger_qpos)
        # an entity can also be a support without a support role (Tool Hang: the frame is manipulated, then holds the tool)
        self.supports = [n for n, e in self.entities.items()
                         if (e.get("role") in SUPPORT_ROLES or e.get("support")) and n in self.geoms]
        self.contactable = [n for n, e in self.entities.items()
                            if n in self.geoms and e.get("role") not in ("end_effector",)]

    def read(self) -> dict[str, Any]:
        if self.scene.generation != self.generation:
            self.resolve()
        d = self.scene.data
        pos, rot = {}, {}
        for name, (kind, i) in self.frame.items():
            if kind == "site":
                pos[name], rot[name] = d.site_xpos[i].copy(), d.site_xmat[i].reshape(3, 3).copy()
            elif kind == "body":
                pos[name], rot[name] = d.xpos[i].copy(), d.xmat[i].reshape(3, 3).copy()
            else:
                pos[name], rot[name] = d.geom_xpos[i].copy(), d.geom_xmat[i].reshape(3, 3).copy()
        pairs = set()
        for g1, g2 in self.scene.contacts():
            pairs.add((g1, g2))
            pairs.add((g2, g1))

        def touching(a: set[int], b: set[int]) -> bool:
            return any((x, y) in pairs for x in a for y in b)

        booleans = {}
        for name in self.contactable:
            g = self.geoms[name]
            lc, rc = touching(g, self.left), touching(g, self.right)
            booleans[f"{name}.left_contact"] = lc
            booleans[f"{name}.right_contact"] = rc
            booleans[f"{name}.held"] = lc and rc
            hands = getattr(self.scene, "hands", None) or {}
            if len(hands) > 1:   # two-arm scenes: which hand holds it
                for hand, (hl, hr) in hands.items():
                    booleans[f"{name}.held_by.{hand}"] = touching(g, hl) and touching(g, hr)
            for sup in self.supports:
                if sup != name:
                    booleans[f"{name}.supported.{sup}"] = touching(g, self.geoms[sup])
        q = d.qpos
        scalars = {f"{n}.joint": float(q[a]) for n, a in self.joint_addr.items()}
        scalars["gripper.opening"] = self.scene.gripper_opening_mm()
        opening = getattr(self.scene, "hand_opening_mm", None)   # a scene whose fingers do not move in opposite signs
        for hand, fq in (getattr(self.scene, "finger_qpos_by_hand", None) or {}).items():
            if hand != "gripper":
                scalars[f"{hand}.opening"] = float(opening(hand)) if opening else float(abs(q[fq[0]] - q[fq[-1]]) * 1000.0)
        arm = np.asarray([q[i] for i in self.arm_qpos])
        margin = float(np.min(np.minimum(arm - self.scene.joint_lower, self.scene.joint_upper - arm)))
        return {"pos": pos, "rot": rot, "scalars": scalars, "booleans": booleans,
                "joints": arm, "joint_margin": margin}


class TrackBuffer:
    """Accumulates per-frame reads and writes them under an hdf5 group."""

    def __init__(self):
        self.frames: list[dict[str, Any]] = []

    def add(self, read: dict[str, Any]) -> None:
        self.frames.append(read)

    def write(self, group: h5py.Group) -> None:
        f0 = self.frames[0]
        t = group.create_group("tracks")
        for name in f0["pos"]:
            t.create_dataset(f"pos/{name}", data=np.stack([f["pos"][name] for f in self.frames]).astype(np.float32))
            t.create_dataset(f"rot/{name}", data=np.stack([f["rot"][name] for f in self.frames]).astype(np.float32))
        for name in f0["scalars"]:
            t.create_dataset(f"scalars/{name}", data=np.asarray([f["scalars"][name] for f in self.frames], np.float32))
        for name in f0["booleans"]:
            t.create_dataset(f"booleans/{name}", data=np.asarray([f["booleans"][name] for f in self.frames], bool))
        t.create_dataset("joints", data=np.stack([f["joints"] for f in self.frames]).astype(np.float32))
        t.create_dataset("joint_margin", data=np.asarray([f["joint_margin"] for f in self.frames], np.float32))


def load_tracks(group: h5py.Group) -> dict[str, Any]:
    t = group["tracks"]
    return {
        "positions": {k: t["pos"][k][()] for k in t["pos"]},
        "rotations": {k: t["rot"][k][()].reshape(-1, 3, 3) for k in t["rot"]},
        "scalars": {k: t["scalars"][k][()] for k in t["scalars"]},
        "booleans": {k: t["booleans"][k][()] for k in t["booleans"]},
        "joints": t["joints"][()],
        "joint_margin": t["joint_margin"][()],
    }


def episodes(src: Path, kind: str):
    """(key, group) of a demo file (data/demo_k) or a recorded-runs shard (ep_<seed>), in index order"""
    f = h5py.File(src, "r")
    grp = f["data"] if "data" in f else f
    keys = sorted(grp, key=lambda k: int(k.rsplit("_", 1)[1]))
    return f, [(k, grp[k]) for k in keys]


def build(run: Path, task_path: Path, kind: str, src: Path, out: Path, max_n: int, shard: int, shards: int) -> int:
    """Replay every episode's recorded states and write its tracks. Demos count as successful; a
    run keeps its success flag and links its states (the attribution replays them for contacts)."""
    from importlib import import_module
    task = json.loads(task_path.read_text())
    n_stages = len(task["stages"])
    scene = import_module(f"{__package__}.scene").Scene(run)
    ex = None
    f, eps = episodes(src, kind)
    eps = eps[:max_n][shard::shards]
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with h5py.File(out, "w") as dst:
        dst.attrs["stage_order"] = json.dumps([s["id"] for s in task["stages"]])
        for key, g in eps:
            seed = int(g.attrs["seed"])
            states = g["states"][()]
            scene.open(kind, seed)
            ex = ex or TrackExtractor(task, scene)
            buf = TrackBuffer()
            for s in states:
                scene.set_state(s)
                buf.add(ex.read())
            o = dst.create_group(key)
            o.attrs["seed"] = seed
            o.attrs["success"] = True if kind == "demo" else str(g.attrs.get("success")) in ("True", "true", "1")
            o.create_dataset("stage_flags", data=np.zeros((len(states), n_stages), bool))
            if kind == "policy":
                o["states"] = h5py.ExternalLink(str(Path(src).resolve()), g.name + "/states")
            buf.write(o)
            n += 1
    f.close()
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True, help="the failure analysis run directory (holds sources.json)")
    ap.add_argument("--task", type=Path, required=True)
    ap.add_argument("--kind", choices=["demo", "policy"], required=True)
    ap.add_argument("--src", type=Path, required=True, help="demo.hdf5 or one recorded-runs shard")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max", type=int, default=10 ** 9)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    a = ap.parse_args()
    n = build(a.run, a.task, a.kind, a.src, a.out, a.max, a.shard, a.shards)
    print(f"{n} episodes -> {a.out}")


if __name__ == "__main__":
    main()
