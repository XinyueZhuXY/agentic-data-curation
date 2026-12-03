"""Portable privileged ``sim.*`` scene tools for RoboSimStudio (RSS) episodes. RSS interpreter.

The privileged skill registry (``sim-privileged-skills``) reads the scene through a small portable surface:
``sim.list_objects`` / ``sim.get_object_obb`` / ``sim.get_part_obb`` / ``sim.list_features`` /
``sim.get_feature`` for geometry, ``sim.get_entity_state`` for a ``SceneEntity``, ``sim.get_articulation``
for a scalar DOF, and ``sim.evaluate_condition`` for milestones and stop conditions. RSS's connector
(``robosimstudio_policy_agent``) ships the first three under different contracts and none of the rest;
this module adds them for any RSS task, from the compiled Newton model alone (no per-task annotation):

* an entity is a scene handle (``env.handles.objects`` / ``statics``); its bodies, collision shapes, joints
  and pose come from the model and the live state;
* an OBB is the axis-aligned box, in the entity's root-body frame, of the corners of every primitive
  collision shape and the vertices of every mesh / convex hull, over all of the entity's bodies at their
  live poses (the RoboTwin provider's ``local_box`` rule); ``extent`` is the HALF size;
* ``grasp_yaw`` is in DEGREES: the heading of the box's longest axis among the two that were not vertical
  when the episode started (RoboTwin's rule);
* an articulation is a prismatic or revolute model joint whose child body belongs to the entity.

Everything reads the simulator on the owner thread (``bus.call``) and steps nothing. Poses are world frame
(RSS task frame, z up); quaternions are ``{w, x, y, z}`` dicts.

``install`` is called by ``runtime.Episode`` for the non-vision profiles only. It adds tools that do not
exist yet and never replaces an existing tool's answer: ``sim.get_object_obb`` keeps RSS's own reply where
RSS has a grasp box and only fills in where RSS refuses ("has no grasp box") or where the name is a
phrase rather than an exact entity name; ``sim.list_objects`` keeps every field and gains ``kind``,
``movable``, ``position``, ``parts`` and ``features``; ``robot.set_grip`` gains an optional ``fraction``
(1 open .. 0 closed, the portable spelling) and is otherwise the same call.
"""
from __future__ import annotations

import inspect
import math
import os
import re
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from gap_core.errors import ToolError

FRAME = "world (RSS task frame: z up, metres; the work surface is near z = 0)"
SOURCE = "privileged"
_WORDS = re.compile(r"[a-z0-9]+")
_PRISMATIC, _REVOLUTE, _FIXED, _FREE = 0, 1, 3, 4
_CORNERS = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=np.float64)


class EntityNotFound(ToolError, KeyError):
    """A name that resolves to no scene entity (a ToolError, and a KeyError as RSS's own lookup raised)."""

    def __str__(self) -> str:                      # ToolError's message, not KeyError's repr
        return f"{self.tool}: {self.detail}"


class NoGeometry(ToolError, ValueError):
    """An entity, part or feature with nothing to box."""

    def __str__(self) -> str:
        return f"{self.tool}: {self.detail}"


# --------------------------------------------------------------------------- small helpers
def _vec3(v: Any) -> dict[str, float]:
    a = np.asarray(v, dtype=np.float64).reshape(-1)
    return {"x": float(a[0]), "y": float(a[1]), "z": float(a[2])}


def _quat(q_xyzw: Any) -> dict[str, float]:
    x, y, z, w = (float(c) for c in np.asarray(q_xyzw, dtype=np.float64).reshape(-1)[:4])
    return {"w": w, "x": x, "y": y, "z": z}


def _mat(q_xyzw: Any) -> np.ndarray:
    x, y, z, w = (float(c) for c in np.asarray(q_xyzw, dtype=np.float64).reshape(-1)[:4])
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _T(xform: Any) -> np.ndarray:
    """4x4 from ``(x, y, z, qx, qy, qz, qw)``."""
    a = np.asarray(xform, dtype=np.float64).reshape(-1)
    out = np.eye(4)
    out[:3, :3] = _mat(a[3:7])
    out[:3, 3] = a[:3]
    return out


def _mat_to_xyzw(R: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation
    return Rotation.from_matrix(np.asarray(R, dtype=np.float64)).as_quat()


def _tokens(s: Any) -> set[str]:
    return set(_WORDS.findall(str(s).lower()))


def _norm(s: Any) -> str:
    return "_".join(_WORDS.findall(str(s).lower()))


def _leaf(label: str) -> str:
    return str(label).rsplit("/", 1)[-1]


def _pick(tool: str, requested: Any, names: list[str], context: str,
          aliases: dict[str, list[str]] | None = None) -> str:
    """One name out of ``names`` for a phrase: exact, case, normalized, shared words (fewest extra words
    wins a tie), substring either way, then an alias (category); refuses anything ambiguous."""
    want = str(requested)
    if want in names:
        return want
    for key in (str.lower, _norm):
        hits = [n for n in names if key(n) == key(want)]
        if len(hits) == 1:
            return hits[0]
    words = _tokens(want)
    if words:
        hits = [n for n in names if words <= _tokens(n)]
        if len(hits) == 1:
            return hits[0]
        if len(hits) > 1:
            extra = {n: len(_tokens(n) - words) for n in hits}
            best = min(extra.values())
            tied = [n for n in hits if extra[n] == best]
            if len(tied) == 1:
                return tied[0]
    wn = _norm(want)
    if wn:
        hits = [n for n in names if _norm(n) and (_norm(n) in wn or wn in _norm(n))]
        if len(hits) == 1:
            return hits[0]
    if aliases:
        hits = [n for n, alts in aliases.items() if any(_norm(a) == wn or (words and words <= _tokens(a))
                                                        for a in alts if a)]
        if len(hits) == 1:
            return hits[0]
    raise EntityNotFound(tool, f"could not resolve {want!r} in {context}; available: {sorted(names)}")


@dataclass
class _Live:
    """One owner-thread read of everything a tool call looks at."""

    body_q: np.ndarray
    body_qd: np.ndarray
    joint_q: np.ndarray
    joint_qd: np.ndarray
    contacts: Any            # frozen ContactQueries over this step's contacts, or None
    info: dict
    step: int


def _frozen_contacts(probe: Any) -> Any:
    if probe is None:
        return None
    from robosimstudio.core.probes.contact import ContactQueries

    out = ContactQueries()
    out.geoms = np.array(getattr(probe, "geoms", np.zeros((0, 2), dtype=np.int32)), copy=True)
    out.impulses = np.array(getattr(probe, "impulses", np.zeros((0, 3))), dtype=np.float64, copy=True)
    out.depths = np.array(getattr(probe, "depths", np.zeros(0)), dtype=np.float64, copy=True)
    out.geom_to_shape = np.asarray(probe.geom_to_shape)
    out.dt = float(getattr(probe, "dt", 1.0))
    return out


# --------------------------------------------------------------------------- the provider
class RssPrivileged:
    """The portable privileged scene provider over one RSS episode (``RssEpisode`` facade + its bus)."""

    def __init__(self, facade: Any, bus: Any, registry: Any = None) -> None:
        self.facade = facade
        self.bus = bus
        self.registry = registry
        self._geo: dict[tuple[int, int], np.ndarray] = {}
        self._geo_model: int | None = None
        self._model_ref: Any = None
        self._static: dict[str, Any] | None = None
        self._sim_tools = None

    # ---------------------------------------------------------------- model access
    @property
    def env(self) -> Any:
        return self.facade.env

    def _model(self) -> Any:
        model = self.env.model
        if model is not self._model_ref:         # a reset that rebuilt the scene: new shapes, sizes, indices
            # held by reference (not id) so a freed model's id can never alias the new one's cache
            self._geo, self._geo_model, self._model_ref = {}, id(model), model
            self._static = None
        return model

    def _static_tables(self) -> dict[str, np.ndarray]:
        model = self._model()
        if self._static is None:
            self._static = {
                "shape_type": model.shape_type.numpy(), "shape_body": model.shape_body.numpy(),
                "shape_flags": model.shape_flags.numpy(), "shape_scale": model.shape_scale.numpy(),
                "shape_xform": model.shape_transform.numpy(),
                "joint_type": model.joint_type.numpy(), "joint_parent": model.joint_parent.numpy(),
                "joint_child": model.joint_child.numpy(), "joint_q_start": model.joint_q_start.numpy(),
                "joint_qd_start": model.joint_qd_start.numpy(), "joint_X_p": model.joint_X_p.numpy(),
                "joint_axis": model.joint_axis.numpy(), "lower": model.joint_limit_lower.numpy(),
                "upper": model.joint_limit_upper.numpy(), "body_com": model.body_com.numpy(),
                "shape_label": list(getattr(model, "shape_label", None) or ()),
                "body_label": list(getattr(model, "body_label", None) or ()),
                "joint_label": list(getattr(model, "joint_label", None) or ()),
            }
        return self._static

    def _live(self) -> _Live:
        def read() -> _Live:
            env = self.env
            state = env.state
            qd = state.body_qd.numpy() if state.body_qd is not None else np.zeros((len(state.body_q.numpy()), 6))
            info = dict(getattr(self.bus.snapshot, "info", None) or {})
            return _Live(body_q=np.array(state.body_q.numpy(), dtype=np.float64),
                         body_qd=np.array(qd, dtype=np.float64),
                         joint_q=np.array(state.joint_q.numpy(), dtype=np.float64),
                         joint_qd=np.array(state.joint_qd.numpy(), dtype=np.float64),
                         contacts=_frozen_contacts(getattr(env, "contacts", None)), info=info,
                         step=int(getattr(env, "step_count", 0)))
        return self.bus.call(read)

    # ---------------------------------------------------------------- entities
    def _handles(self) -> Any:
        return self.env.handles

    def names(self) -> list[str]:
        h = self._handles()
        return sorted(h.objects) + sorted(n for n in h.statics if n not in h.objects)

    def handle(self, name: str) -> Any:
        h = self._handles()
        return h.objects[name] if name in h.objects else h.statics[name]

    def resolve(self, tool: str, name: Any) -> str:
        if not isinstance(name, str) or not name.strip():
            raise EntityNotFound(tool, f"entity name must be a non-empty string, got {name!r}; "
                                       f"available: {self.names()}")
        aliases = {n: [getattr(self.handle(n), "category", "")] for n in self.names()}
        return _pick(tool, name, self.names(), "scene entities", aliases)

    def bodies(self, name: str) -> tuple[int, ...]:
        h = self.handle(name)
        if h.bodies:
            return tuple(int(b) for b in h.bodies)
        return (int(h.body),) if int(h.body) >= 0 else ()

    def root_pose(self, name: str, live: _Live) -> np.ndarray:
        """World pose ``(x, y, z, qx, qy, qz, qw)`` of the entity's root body (its xform when bodiless)."""
        h = self.handle(name)
        if int(h.body) < 0:
            return np.asarray(h.xform, dtype=np.float64)
        return np.asarray(live.body_q[int(h.body)], dtype=np.float64)

    def body_pose(self, body: int, live: _Live) -> np.ndarray:
        return np.asarray(live.body_q[int(body)], dtype=np.float64) if body >= 0 else \
            np.array([0, 0, 0, 0, 0, 0, 1], dtype=np.float64)

    def _box_shapes(self, shapes: Any) -> list[int]:
        """The shapes a box is made of: the colliding ones, or every non-site shape when none collides."""
        import newton

        t = self._static_tables()
        site, collide = int(newton.ShapeFlags.SITE), int(newton.ShapeFlags.COLLIDE_SHAPES)
        shapes = [int(s) for s in shapes if not (int(t["shape_flags"][int(s)]) & site)]
        colliding = [s for s in shapes if int(t["shape_flags"][s]) & collide]
        return colliding or shapes

    def entity_shapes(self, name: str) -> list[int]:
        h = self.handle(name)
        shapes = list(h.collision_shapes) if len(h.collision_shapes) else list(h.shapes)
        return self._box_shapes(shapes if len(shapes) else h.shapes)

    def _shape_points(self, shape: int) -> np.ndarray:
        """Points spanning one shape, in its body's frame (cached per model)."""
        import newton

        self._model()
        key = (self._geo_model or 0, int(shape))
        if key in self._geo:
            return self._geo[key]
        t = self._static_tables()
        kind = newton.GeoType(int(t["shape_type"][shape]))
        scale = np.asarray(t["shape_scale"][shape], dtype=np.float64)
        G = newton.GeoType
        if kind == G.BOX or kind == G.ELLIPSOID:
            local = _CORNERS * scale[:3]
        elif kind == G.SPHERE:
            local = _CORNERS * scale[0]
        elif kind in (G.CAPSULE, G.CYLINDER, G.CONE):
            r, h = float(scale[0]), float(scale[1])
            local = _CORNERS * np.array([r, r, h + (r if kind == G.CAPSULE else 0.0)])
        elif kind == G.MESH or kind == getattr(G, "CONVEX_MESH", G.MESH):
            mesh = self.env.model.shape_source[shape]
            verts = getattr(mesh, "vertices", None)
            if verts is None or len(verts) == 0:
                local = np.zeros((0, 3))
            else:
                local = np.asarray(verts, dtype=np.float64).reshape(-1, 3) * scale[:3]
        else:                                       # planes, height fields, gaussians: no finite box
            local = np.zeros((0, 3))
        if len(local):
            local = local @ _mat(t["shape_xform"][shape][3:7]).T + np.asarray(t["shape_xform"][shape][:3])
        self._geo[key] = local
        return local

    def box_in_frame(self, shapes: list[int], frame_pose: np.ndarray, live: _Live) -> tuple[np.ndarray, np.ndarray]:
        """``(lo, hi)`` of the shapes' points, expressed in ``frame_pose``'s frame."""
        t = self._static_tables()
        inv = np.linalg.inv(_T(frame_pose))
        pts = []
        for s in shapes:
            local = self._shape_points(s)
            if not len(local):
                continue
            body = int(t["shape_body"][s])
            M = inv @ _T(self.body_pose(body, live))
            pts.append(local @ M[:3, :3].T + M[:3, 3])
        if not pts:
            raise NoGeometry("sim.get_object_obb", "no collision geometry to box")
        allp = np.concatenate(pts)
        return allp.min(0), allp.max(0)

    def up_axis(self, name: str, live: _Live) -> tuple[int, float]:
        """The entity's own axis that pointed up when this episode started (RoboTwin's rule), and its sign."""
        start = (getattr(self.facade, "reset_info", None) or {}).get("objects_start") or {}
        pose = start.get(name)
        q = np.asarray(pose, dtype=np.float64)[3:7] if pose is not None and len(pose) >= 7 else \
            self.root_pose(name, live)[3:7]
        R = _mat(q)
        i = int(np.argmax(np.abs(R[2, :])))
        return i, float(np.sign(R[2, i]) or 1.0)

    def obb(self, name: str, live: _Live, tool: str = "sim.get_object_obb") -> dict[str, Any]:
        pose = self.root_pose(name, live)
        shapes = self.entity_shapes(name)
        try:
            lo, hi = self.box_in_frame(shapes, pose, live)
        except NoGeometry:
            raise NoGeometry(tool, f"{name!r} has no collision geometry to box") from None
        R = _mat(pose[3:7])
        center_local = (lo + hi) / 2.0
        half = (hi - lo) / 2.0
        up, _ = self.up_axis(name, live)
        horiz = [i for i in range(3) if i != up]
        long_i = max(horiz, key=lambda i: float(half[i]))
        axis = R[:, long_i]
        return {"pose": pose, "R": R, "center_local": center_local, "center": pose[:3] + R @ center_local,
                "half": half, "long_axis": long_i, "up_axis": up,
                "grasp_yaw_deg": math.degrees(math.atan2(float(axis[1]), float(axis[0])))}

    @staticmethod
    def _corners_world(center: np.ndarray, half: np.ndarray, R: np.ndarray) -> np.ndarray:
        return center + (_CORNERS * half) @ R.T

    def kind(self, name: str) -> str:
        if self.is_movable(name):
            return "object"
        return "articulation" if self.articulations(name) else "fixture"

    def is_movable(self, name: str) -> bool:
        """Hangs on a free joint (a hand can carry it away)."""
        h = self.handle(name)
        if int(h.body) < 0:
            return False
        t = self._static_tables()
        root = int(h.body)
        for j in range(len(t["joint_child"])):
            if int(t["joint_child"][j]) == root:
                return int(t["joint_type"][j]) == _FREE
        return False

    # ---------------------------------------------------------------- parts and features
    def _body_name(self, body: int) -> str:
        labels = self._static_tables()["body_label"]
        return _leaf(labels[body]) if 0 <= body < len(labels) else f"body_{body}"

    def parts(self, name: str) -> dict[str, int]:
        """Part name -> body, for an entity of more than one body (every body of it, root included)."""
        bodies = self.bodies(name)
        if len(bodies) < 2:
            return {}
        return {self._body_name(b): b for b in bodies}

    def _subtree(self, name: str, body: int) -> list[int]:
        t = self._static_tables()
        mine = set(self.bodies(name))
        parent_of = {int(t["joint_child"][j]): int(t["joint_parent"][j]) for j in range(len(t["joint_child"]))}
        out = []
        for b in mine:
            x = b
            while x >= 0:
                if x == body:
                    out.append(b)
                    break
                x = parent_of.get(x, -1)
        return out

    def part_shapes(self, name: str, body: int) -> list[int]:
        t = self._static_tables()
        sub = set(self._subtree(name, body))
        h = self.handle(name)
        pool = [int(s) for s in h.shapes] if len(h.shapes) else []
        return self._box_shapes([s for s in pool if int(t["shape_body"][s]) in sub])

    def features(self, name: str) -> dict[str, list[int]]:
        """Feature name -> shapes: every labelled non-site shape of the entity, plus each family of shapes
        whose labels differ only in trailing indices (``tray_rim_0``..``tray_rim_3`` -> ``tray_rim``)."""
        import newton

        t = self._static_tables()
        site = int(newton.ShapeFlags.SITE)
        labels = t["shape_label"]
        h = self.handle(name)
        out: dict[str, list[int]] = {}
        families: dict[str, list[int]] = {}
        for s in (int(v) for v in h.shapes):
            if int(t["shape_flags"][s]) & site or s >= len(labels) or not labels[s]:
                continue
            leaf = _leaf(labels[s])
            out.setdefault(leaf, []).append(s)
            stem = re.sub(r"(_\d+)+$", "", leaf)
            if stem != leaf and stem:
                families.setdefault(stem, []).append(s)
        for stem, shapes in families.items():
            if len(shapes) >= 2 and stem not in out:
                out[stem] = shapes
        return out

    def feature_box(self, name: str, shapes: list[int], live: _Live) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(center, half, quat_xyzw)``: one shape in its own frame; a family in the root body's frame."""
        t = self._static_tables()
        if len(shapes) == 1:
            s = shapes[0]
            local = self._shape_points(s)
            if not len(local):
                raise NoGeometry("sim.get_feature", f"shape of {name!r} has no finite geometry")
            sx = np.asarray(t["shape_xform"][s], dtype=np.float64)
            in_shape = (local - sx[:3]) @ _mat(sx[3:7])          # back into the shape's own frame
            lo, hi = in_shape.min(0), in_shape.max(0)
            W = _T(self.body_pose(int(t["shape_body"][s]), live)) @ _T(sx)
            center = W[:3, :3] @ ((lo + hi) / 2.0) + W[:3, 3]
            return center, (hi - lo) / 2.0, _mat_to_xyzw(W[:3, :3])
        pose = self.root_pose(name, live)
        lo, hi = self.box_in_frame(shapes, pose, live)
        R = _mat(pose[3:7])
        return pose[:3] + R @ ((lo + hi) / 2.0), (hi - lo) / 2.0, np.asarray(pose[3:7])

    # ---------------------------------------------------------------- articulations
    def _scalar_joints(self, name: str) -> list[int]:
        t = self._static_tables()
        mine = set(self.bodies(name))
        return [j for j in range(len(t["joint_child"]))
                if int(t["joint_child"][j]) in mine and int(t["joint_type"][j]) in (_PRISMATIC, _REVOLUTE)]

    def _joint_name(self, j: int) -> str:
        labels = self._static_tables()["joint_label"]
        return _leaf(labels[j]) if 0 <= j < len(labels) else f"joint_{j}"

    def articulations(self, name: str) -> dict[str, int]:
        return {self._joint_name(j): j for j in self._scalar_joints(name)}

    def _top_level(self, name: str, joints: list[int]) -> list[int]:
        """Joints with no other scalar joint of the entity between their parent body and the root."""
        t = self._static_tables()
        scalar_child = {int(t["joint_child"][j]) for j in self._scalar_joints(name)}
        parent_of = {int(t["joint_child"][j]): int(t["joint_parent"][j]) for j in range(len(t["joint_child"]))}
        root = int(self.handle(name).body)
        out = []
        for j in joints:
            x, top = int(t["joint_parent"][j]), True
            while x >= 0 and x != root:
                if x in scalar_child:
                    top = False
                    break
                x = parent_of.get(x, -1)
            if int(t["joint_child"][j]) == root or top:
                out.append(j)
        return out

    def pick_joint(self, tool: str, name: str, articulation: str = "") -> int:
        arts = self.articulations(name)
        if not arts:
            raise EntityNotFound(tool, f"{name!r} has no prismatic or revolute joint (a rigid object)")
        t = self._static_tables()
        root = int(self.handle(name).body)
        joints = list(arts.values())
        top = self._top_level(name, joints)
        if not articulation:
            own = [j for j in joints if int(t["joint_child"][j]) == root]
            if own:
                return own[0]
            if len(top) == 1:
                return top[0]
            raise EntityNotFound(tool, f"{name!r} has several articulations; name one of {sorted(arts)} "
                                       f"(top level: {sorted(self._joint_name(j) for j in top)})")
        top_names = {self._joint_name(j): j for j in top}
        try:
            return top_names[_pick(tool, articulation, list(top_names), f"top-level articulations of {name!r}")]
        except EntityNotFound:
            return arts[_pick(tool, articulation, list(arts), f"articulations of {name!r}")]

    def _owner_name(self, body: int) -> str:
        if body < 0:
            return "world"
        for n in self.names():
            if int(self.handle(n).body) == body:
                return n
        return self._body_name(body)

    def articulation_state(self, name: str, j: int, live: _Live) -> dict[str, Any]:
        t = self._static_tables()
        kind = "prismatic" if int(t["joint_type"][j]) == _PRISMATIC else "revolute"
        qs, ds = int(t["joint_q_start"][j]), int(t["joint_qd_start"][j])
        parent, child = int(t["joint_parent"][j]), int(t["joint_child"][j])
        frame = _T(self.body_pose(parent, live)) @ _T(t["joint_X_p"][j])
        axis = frame[:3, :3] @ np.asarray(t["joint_axis"][ds], dtype=np.float64)
        axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
        lower, upper = float(t["lower"][ds]), float(t["upper"][ds])
        position = float(live.joint_q[qs])
        finite = math.isfinite(lower) and math.isfinite(upper) and upper - lower > 1e-12 and abs(upper) < 1e5 \
            and abs(lower) < 1e5
        progress = (position - lower) / (upper - lower) if finite else None
        return {"name": self._joint_name(j), "entity": name, "parent": self._owner_name(parent),
                "child": self._owner_name(child), "kind": kind, "axis": _vec3(axis), "pivot": _vec3(frame[:3, 3]),
                "position": position, "velocity": float(live.joint_qd[ds]),
                "lower": lower if finite else None, "upper": upper if finite else None,
                "progress": progress, "units": "m" if kind == "prismatic" else "rad",
                "frame": "world", "frame_convention": FRAME, "source": SOURCE}

    # ---------------------------------------------------------------- scene entity
    def scene_entity(self, name: str, live: _Live) -> dict[str, Any]:
        box = self.obb(name, live, tool="sim.get_entity_state")
        pose = box["pose"]
        h = self.handle(name)
        vel = live.body_qd[int(h.body)] if int(h.body) >= 0 else np.zeros(6)
        return {"name": name, "kind": self.kind(name), "movable": self.is_movable(name),
                "pose": {"position": _vec3(pose[:3]), "rotation": _quat(pose[3:7])},
                "obb": {"center": _vec3(box["center"]), "extent": _vec3(box["half"]),
                        "orientation": _quat(pose[3:7])},
                "velocity": {"linear": _vec3(vel[:3]), "angular": _vec3(vel[3:6])},
                "parts": list(self.parts(name)), "features": sorted(self.features(name)),
                "articulations": sorted(self.articulations(name)),
                "category": str(getattr(h, "category", "") or ""), "static": bool(getattr(h, "static", False)),
                "frame": "world", "frame_convention": FRAME, "source": SOURCE}

    # ================================================================ tools
    def list_objects_extra(self, listing: dict[str, Any]) -> dict[str, Any]:
        live = self._live()
        out = dict(listing)
        rows = []
        for row in listing.get("objects", []):
            row = dict(row)
            n = row.get("name")
            if n in self.names():
                row.setdefault("kind", self.kind(n))
                row.setdefault("movable", self.is_movable(n))
                row.setdefault("position", _vec3(self.root_pose(n, live)[:3]))
                row.setdefault("parts", list(self.parts(n)))
                row.setdefault("features", sorted(self.features(n)))
            rows.append(row)
        out["objects"] = rows
        out.setdefault("frame", "world")
        out.setdefault("frame_convention", FRAME)
        out.setdefault("source", SOURCE)
        return out

    def get_object_obb(self, object_name: str, handle_frac: float = 0.0) -> dict[str, Any]:
        """The RoboTwin/gap portable box (plus RSS's grasp fields, same names and meanings, except
        ``grasp_yaw`` which is in degrees here as in the portable contract; ``grasp_yaw_rad`` keeps radians)."""
        n = self.resolve("sim.get_object_obb", object_name)
        live = self._live()
        b = self.obb(n, live)
        R, half, center, li = b["R"], b["half"], b["center"], b["long_axis"]
        corners = self._corners_world(center, half, R)
        span = self._gripper_span()
        # RSS's handle slide: towards the light end of the long axis (away from the centre of mass)
        t = self._static_tables()
        h = self.handle(n)
        grasp_local = b["center_local"].copy()
        if handle_frac and int(h.body) >= 0:
            com = np.asarray(t["body_com"][int(h.body)], dtype=np.float64)
            head = np.sign(com[li] - grasp_local[li])
            grasp_local[li] += -(head if head != 0 else 1.0) * float(handle_frac) * half[li]
        grasp_point = b["pose"][:3] + R @ grasp_local
        grasp_half = half.copy()
        if span:
            grasp_half[li] = min(grasp_half[li], span * 0.5)
        grasp_width = float(2.0 * max(half[i] for i in range(3) if i not in (li, b["up_axis"])))
        yaw_rad = math.radians(b["grasp_yaw_deg"])
        orientation = _quat(b["pose"][3:7])
        out = {"name": n,
               "obb": {"center": _vec3(center), "extent": _vec3(half), "orientation": orientation},
               "grasp_yaw": b["grasp_yaw_deg"],
               "grasp_yaw_rad": yaw_rad,
               "grasp_heading_deg": b["grasp_yaw_deg"] + 90.0,
               "grasp_obb": {"center": _vec3(grasp_point), "extent": _vec3(grasp_half), "orientation": orientation},
               "grasp_position": _vec3(grasp_point),
               "grasp_width": grasp_width,
               "fits_gripper": bool(span and grasp_width < span),
               "long_axis": int(li),
               "up_axis": "xyz"[b["up_axis"]],
               "top_z": float(corners[:, 2].max()), "bottom_z": float(corners[:, 2].min()),
               "note": "extent = half sizes along the object's own x, y, z axes (orientation); from its collision "
                       "geometry; grasp_yaw in degrees (long horizontal axis heading)",
               "frame": "world", "frame_convention": FRAME, "source": SOURCE}
        q = self._grasp_quat(yaw_rad)
        if q is not None:
            out["grasp_quat"] = q
        return out

    def _gripper_span(self) -> float:
        try:
            info = self.registry.invoke("robot.describe_gripper", None) if self.registry is not None else {}
            return float(info.get("span_m", 0.0) or 0.0)
        except Exception:  # noqa: BLE001 - optional garnish
            return 0.0

    def _grasp_quat(self, yaw_rad: float) -> dict[str, float] | None:
        try:
            if self._sim_tools is None:
                from robosimstudio_policy_agent.sim_tools import SimTools
                self._sim_tools = SimTools(self.env, self.bus)
            return self._sim_tools._grasp_quat(yaw_rad)
        except Exception:  # noqa: BLE001 - optional garnish
            return None

    def get_part_obb(self, object_name: str, part_name: str) -> dict[str, Any]:
        tool = "sim.get_part_obb"
        n = self.resolve(tool, object_name)
        parts = self.parts(n)
        if not parts:
            raise EntityNotFound(tool, f"{n!r} is a single rigid body; it has no named parts")
        p = _pick(tool, part_name, list(parts), f"parts of {n!r}")
        live = self._live()
        body = parts[p]
        shapes = self.part_shapes(n, body)
        if not shapes:
            raise NoGeometry(tool, f"part {p!r} of {n!r} has no geometry")
        pose = self.body_pose(body, live)
        lo, hi = self.box_in_frame(shapes, pose, live)
        R = _mat(pose[3:7])
        half = (hi - lo) / 2.0
        up = int(np.argmax(np.abs(R[2, :])))
        long_i = max((i for i in range(3) if i != up), key=lambda i: float(half[i]))
        axis = R[:, long_i]
        return {"name": p, "parent": n,
                "obb": {"center": _vec3(pose[:3] + R @ ((lo + hi) / 2.0)), "extent": _vec3(half),
                        "orientation": _quat(pose[3:7])},
                "grasp_yaw": math.degrees(math.atan2(float(axis[1]), float(axis[0]))),
                "frame": "world", "frame_convention": FRAME, "source": SOURCE}

    def list_features(self, entity: str) -> dict[str, Any]:
        n = self.resolve("sim.list_features", entity)
        return {"entity": n, "features": sorted(self.features(n)), "source": SOURCE}

    def get_feature(self, entity: str, feature: str, kind: str = "part", axis: str = "long", axis_sign: int = 1,
                    radius_inner: float = 0.0, insertion_depth: float = 0.0) -> dict[str, Any]:
        """graph-as-policy's ``PrivilegedSimTools.get_feature``, over RSS's labelled shapes."""
        tool = "sim.get_feature"
        root = self.resolve(tool, entity)
        feats = self.features(root)
        if not feats:
            raise EntityNotFound(tool, f"{root!r} has no labelled shapes to offer as features")
        selected = _pick(tool, feature, list(feats), f"features of {root!r}")
        live = self._live()
        center, half, quat = self.feature_box(root, feats[selected], live)
        pose = {"position": _vec3(center), "rotation": _quat(quat)}
        payload: dict[str, Any] = {"name": selected, "parent": root, "kind": kind, "pose": pose,
                                   "obb": {"center": _vec3(center), "extent": _vec3(half), "orientation": _quat(quat)},
                                   "frame": "world", "source": SOURCE}
        semantic_kind = "shaft" if kind == "handle" else kind
        if semantic_kind in {"loop", "shaft", "tip", "aperture", "surface", "region"}:
            if semantic_kind in {"loop", "aperture"} and radius_inner <= 0.0:
                raise ToolError(tool, f"{semantic_kind} requires radius_inner")
            if axis in {"x", "y", "z"}:
                index = {"x": 0, "y": 1, "z": 2}[axis]
            elif axis == "long":
                index = int(np.argmax(half))
            elif axis == "short":
                index = int(np.argmin(half))
            else:
                raise ToolError(tool, "axis must be x, y, z, long, or short")
            direction = _mat(quat)[:, index] * (1.0 if axis_sign >= 0 else -1.0)
            other = [float(half[i]) for i in range(3) if i != index]
            functional: dict[str, Any] = {"kind": semantic_kind, "pose": pose, "axis": _vec3(direction),
                                          "description": f"privileged feature {selected} of {root}",
                                          "confidence": 1.0, "fit_quality": 1.0}
            if semantic_kind in {"shaft", "tip"}:
                functional["radius_outer"] = min(other)
                functional["length"] = 2.0 * float(half[index])
            if semantic_kind in {"loop", "aperture"}:
                functional["radius_inner"] = float(radius_inner)
            if insertion_depth > 0.0:
                functional["insertion_depth"] = float(insertion_depth)
            payload["functional"] = functional
        return {"feature": payload}

    def get_entity_state(self, entity: str) -> dict[str, Any]:
        n = self.resolve("sim.get_entity_state", entity)
        return {"entity": self.scene_entity(n, self._live())}

    def list_articulations(self, entity: str = "") -> dict[str, Any]:
        live = self._live()
        names = [self.resolve("sim.list_articulations", entity)] if entity else self.names()
        rows = []
        for n in names:
            for j in self._scalar_joints(n):
                rows.append(self.articulation_state(n, j, live))
        return {"articulations": rows, "source": SOURCE}

    def get_articulation(self, entity: str, articulation: str = "") -> dict[str, Any]:
        tool = "sim.get_articulation"
        n = self.resolve(tool, entity)
        j = self.pick_joint(tool, n, articulation)
        return {"articulation": self.articulation_state(n, j, self._live())}

    def get_object_joints(self, object_name: str) -> dict[str, Any]:
        """RoboTwin's ``sim.get_object_joints``: every scalar joint (name, position, limits) plus type and axis."""
        tool = "sim.get_object_joints"
        n = self.resolve(tool, object_name)
        joints = self._scalar_joints(n)
        if not joints:
            raise ToolError(tool, f"{n} is a rigid object, not an articulation")
        live = self._live()
        rows = []
        for j in joints:
            s = self.articulation_state(n, j, live)
            rows.append({"name": s["name"], "position": s["position"],
                         "limits": [s["lower"] if s["lower"] is not None else -math.inf,
                                    s["upper"] if s["upper"] is not None else math.inf],
                         "type": s["kind"], "velocity": s["velocity"], "progress": s["progress"],
                         "axis": s["axis"], "pivot": s["pivot"]})
        return {"name": n, "joints": rows, "source": SOURCE}

    def get_success(self) -> dict[str, Any]:
        live = self._live()
        return {"success": bool(live.info.get("success", False)), "frames": live.step, "source": SOURCE}

    # ---------------------------------------------------------------- conditions
    def evaluate_condition(self, condition: Any) -> dict[str, Any]:
        live = self._live()
        satisfied, diagnostics = self._eval(condition, live)
        return {"satisfied": bool(satisfied), "condition": condition, "diagnostics": diagnostics,
                "step": live.step, "frame": "world", "source": SOURCE}

    _HEADS = ("all", "any", "not", "holding", "touching", "inside", "on", "near", "settled", "articulation",
              "upright", "success", "task_success")

    def _eval(self, cond: Any, live: _Live) -> tuple[bool, dict[str, Any]]:
        tool = "sim.evaluate_condition"
        if isinstance(cond, (list, tuple)):
            cond = {"all": list(cond)}
        if not isinstance(cond, dict) or len(cond) != 1:
            raise ToolError(tool, f"a condition is a one-key mapping {{head: arguments}} with head in "
                                  f"{list(self._HEADS)}; got {cond!r}")
        (head, args), = cond.items()
        if head in ("all", "any"):
            if not isinstance(args, (list, tuple)) or not args:
                raise ToolError(tool, f"{head!r} takes a non-empty list of conditions")
            parts = [self._eval(c, live) for c in args]
            ok = all(p[0] for p in parts) if head == "all" else any(p[0] for p in parts)
            return ok, {head: [{"satisfied": p[0], "diagnostics": p[1]} for p in parts]}
        if head == "not":
            ok, diag = self._eval(args, live)
            return (not ok), {"not": {"satisfied": ok, "diagnostics": diag}}
        if head in ("success", "task_success"):
            ok = bool(live.info.get("success", False))
            return ok, {"native_success": ok, "metrics": _plain(live.info.get("metrics") or {})}
        if not isinstance(args, dict):
            raise ToolError(tool, f"{head!r} takes a mapping of arguments, got {args!r}")
        fn = getattr(self, f"_c_{head}", None)
        if fn is None:
            raise ToolError(tool, f"unknown condition {head!r}; known: {list(self._HEADS)}")
        params = inspect.signature(fn).parameters
        unknown = sorted(k for k in args if k not in params or k == "live")
        if unknown:
            raise ToolError(tool, f"{head!r} does not take {unknown}; it takes "
                                  f"{[p for p in params if p != 'live']}")
        try:
            return fn(live=live, **args)
        except TypeError as exc:
            raise ToolError(tool, f"{head!r}: {exc}") from None

    def _shapes_of(self, tool: str, who: str) -> tuple[str, list[int]]:
        """Collision shapes of an entity, an arm (``left``, ``arm:work``) or the whole robot (``robot``)."""
        h = self._handles()
        key = str(who)
        if key in ("robot", "robots", "arms", "hand", "hands", "gripper", "grippers"):
            return "robot", [int(s) for s in getattr(h, "robot_shapes", ())]
        role = key.partition(":")[2] if key.startswith("arm:") else key
        if role in h.arms or (key.startswith("arm:") and role in ("work", "support")):
            try:
                arm = h.arm(role)
                return f"arm:{arm.name}", [int(s) for s in arm.shapes]
            except KeyError:
                pass
        n = self.resolve(tool, key)
        hh = self.handle(n)
        return n, [int(s) for s in (hh.collision_shapes if len(hh.collision_shapes) else hh.shapes)]

    def _c_holding(self, live: _Live, entity: str, arm: str = "", max_angle: float = 80.0):
        tool = "sim.evaluate_condition"
        n, shapes = self._shapes_of(tool, entity)
        arms = self._handles().arms
        if arm:
            names = [self._handles().arm(arm).name] if (arm in arms or arm in ("work", "support")) else None
            if names is None:
                raise ToolError(tool, f"no arm {arm!r}; arms are {sorted(arms)}")
        else:
            names = sorted(arms)
        held = {}
        for a in names:
            hand = arms[a]
            ok = False
            if live.contacts is not None and hand.finger_groups:
                ok = bool(live.contacts.check_grasp(hand.finger_groups, shapes, live.body_q,
                                                    open_axis_signs=hand.open_axis_signs, max_angle=max_angle))
                # RSS's answer where it says held, otherwise the same contact-and-squeeze test as
                # sim.check_grasp (grasp_state), so the two tools agree. Entities only (not arm/robot groups).
                if not ok and n in self.names() and os.environ.get("RSS_CHECKGRASP_V2", "1") != "0":
                    try:
                        ok = bool(self.grasp_state(n, arm=a, max_angle=max_angle, live=live)["held"])
                    except Exception:  # noqa: BLE001 - the measurement never costs RSS's answer
                        pass
            held[a] = ok
        return any(held.values()), {"entity": n, "held_by": held}

    # ---------------------------------------------------------------- grasp
    def _pad_centre(self, shapes: list[int], live: _Live) -> np.ndarray | None:
        """World centroid of one finger side's collision geometry (vertices / primitive corners)."""
        t = self._static_tables()
        pts = []
        for s in shapes:
            local = self._shape_points(int(s))
            if not len(local):
                continue
            M = _T(self.body_pose(int(t["shape_body"][int(s)]), live))
            pts.append(local @ M[:3, :3].T + M[:3, 3])
        return np.concatenate(pts).mean(0) if pts else None

    def grasp_state(self, object_name: str, arm: str = "", max_angle: float = 80.0,
                    live: _Live | None = None) -> dict[str, Any]:
        """Contact-and-squeeze grasp test of ``object_name`` by one hand, from this step's contacts.

        Held when (1) a collision shape of *each* finger side is in contact with a collision shape of the
        object (any of its bodies), (2) on each side the object pushes that finger outwards: the impulse on
        the side is within ``max_angle`` of the side's opening direction, which is measured from the geometry
        (the line from the other side's pad centroid to this side's), and (3) the jaw is not fully closed.
        Also reports whether the object is supported by the robot alone (``lifted``). Reads only.
        """
        h = self._handles()
        live = live if live is not None else self._live()
        name = arm if (arm and arm in h.arms) else h.work_arm
        hand = h.arms.get(name) if name else None
        obj = h.entity(object_name)
        oshapes = [int(s) for s in (obj.collision_shapes if len(obj.collision_shapes) else obj.shapes)]
        out: dict[str, Any] = {"arm": name or None}
        if hand is None or not hand.finger_groups or live.contacts is None or len(hand.finger_groups) < 2:
            out.update(held=False, reason="no contact probe or no finger sides for this arm")
            return out
        side_shapes = [[int(s) for _, shapes in group for s in shapes] for group in hand.finger_groups[:2]]
        centres = [self._pad_centre(s, live) for s in side_shapes]
        sides = []
        for i, shapes in enumerate(side_shapes):
            imp = np.asarray(live.contacts.pairwise_impulse(shapes, oshapes), dtype=np.float64)
            mag = float(np.linalg.norm(imp))
            touching = bool(mag >= 1.0e-6)
            angle = None
            if touching and centres[0] is not None and centres[1] is not None:
                opens = centres[i] - centres[1 - i]
                n = float(np.linalg.norm(opens))
                if n > 1e-9:
                    c = float(np.clip(np.dot(imp, opens) / (mag * n), -1.0, 1.0))
                    angle = float(np.degrees(np.arccos(c)))
            sides.append({"contact": touching, "impulse_Ns": mag,
                          "angle_to_opening_deg": None if angle is None else round(angle, 1)})
        q = live.joint_q[list(hand.gripper_coords)] if hand.gripper_coords else np.zeros(0)
        open_fraction = None
        if len(q):
            open_q, closed_q = hand._finger_limits(len(q))
            travel = np.abs(np.asarray(open_q) - np.asarray(closed_q))
            if float(np.mean(travel)) > 1e-9:       # 1 open .. 0 closed, direction-aware (ArmHandle)
                open_fraction = float(1.0 - hand.closing_travel(q) / float(np.mean(travel)))
        # fully closed: the two sides touch each other (nothing between them), or the jaw is at its closed stop
        jaws_touch = bool(live.contacts.in_contact(side_shapes[0], side_shapes[1]))
        fully_closed = jaws_touch or (open_fraction is not None and open_fraction <= 0.005)
        both = all(s["contact"] for s in sides)
        squeeze = both and all(s["angle_to_opening_deg"] is not None and s["angle_to_opening_deg"] <= max_angle
                               for s in sides)
        # what else bears on the object (not the robot): none while both sides touch it means it is lifted
        t = self._static_tables()
        robot = set(int(s) for s in getattr(h, "robot_shapes", ()))
        for other_hand in h.arms.values():
            robot |= {int(s) for s in getattr(other_hand, "shapes", ())}
            robot |= {int(s) for group in other_hand.finger_groups for _, shapes in group for s in shapes}
        own = set(oshapes)
        others: set[str] = set()
        if len(live.contacts.geoms):
            a, b = live.contacts._shape_pairs()
            mag = np.linalg.norm(live.contacts.impulses, axis=1)
            for k in range(len(a)):
                if mag[k] <= 1.0e-6 or (a[k] in own) == (b[k] in own):
                    continue
                other = int(b[k] if a[k] in own else a[k])
                if other in robot:
                    continue
                body = int(t["shape_body"][other])
                others.add(self._owner_name(body) if body >= 0 else "world")
        lifted = bool(both and not others)
        out.update(held=bool(squeeze and not fully_closed), fingers_in_contact=[s["contact"] for s in sides],
                   sides=sides, grip_open_fraction=None if open_fraction is None else round(open_fraction, 4),
                   fully_closed=bool(fully_closed), lifted=lifted, also_touching=sorted(others), step=live.step)
        return out

    def _c_touching(self, live: _Live, a: str, b: str = ""):
        tool = "sim.evaluate_condition"
        na, sa = self._shapes_of(tool, a)
        if live.contacts is None:
            return False, {"a": na, "b": b or "anything", "contact": False, "note": "no contact probe"}
        if b:
            nb, sb = self._shapes_of(tool, b)
            impulse = live.contacts.pairwise_impulse(sa, sb)
            ok = bool(live.contacts.in_contact(sa, sb))
            return ok, {"a": na, "b": nb, "contact": ok, "impulse_Ns": float(np.linalg.norm(impulse))}
        ok = bool(live.contacts.touching(sa))
        return ok, {"a": na, "b": "anything", "contact": ok}

    def _box_world(self, name: str, live: _Live) -> dict[str, Any]:
        b = self.obb(name, live, tool="sim.evaluate_condition")
        corners = self._corners_world(b["center"], b["half"], b["R"])
        return {**b, "corners": corners, "bottom": float(corners[:, 2].min()), "top": float(corners[:, 2].max())}

    @staticmethod
    def _horizontal_axes(R: np.ndarray) -> list[int]:
        up = int(np.argmax(np.abs(R[2, :])))
        return [i for i in range(3) if i != up]

    def _c_inside(self, live: _Live, entity: str, container: str, require_contact: bool = False,
                  tolerance_m: float = 0.0):
        tool = "sim.evaluate_condition"
        n = self.resolve(tool, entity)
        c = self.resolve(tool, container)
        E, C = self._box_world(n, live), self._box_world(c, live)
        local = C["R"].T @ (E["center"] - C["center"])
        axes = self._horizontal_axes(C["R"])
        within = all(abs(float(local[i])) <= float(C["half"][i]) + float(tolerance_m) for i in axes)
        z_ok = (E["bottom"] >= C["bottom"] - float(tolerance_m) - 1e-3) and (E["center"][2] <= C["top"] + float(tolerance_m))
        contact = None
        ok = within and z_ok
        if require_contact:
            contact = bool(live.contacts is not None and live.contacts.in_contact(
                self._shapes_of(tool, n)[1], self._shapes_of(tool, c)[1]))
            ok = ok and contact
        return ok, {"entity": n, "container": c, "center_in_container_frame": _vec3(local),
                    "container_half_extent": _vec3(C["half"]), "footprint_inside": within,
                    "entity_bottom_z": E["bottom"], "container_bottom_z": C["bottom"],
                    "entity_center_z": float(E["center"][2]), "container_top_z": C["top"], "height_ok": z_ok,
                    "contact": contact}

    def _c_on(self, live: _Live, entity: str, support: str, tolerance_m: float = 0.02, strict: bool = False):
        tool = "sim.evaluate_condition"
        n = self.resolve(tool, entity)
        s = self.resolve(tool, support)
        E, S = self._box_world(n, live), self._box_world(s, live)
        local = S["R"].T @ (E["center"] - S["center"])
        axes = self._horizontal_axes(S["R"])
        margin = 0.0 if strict else float(tolerance_m)
        footprint = all(abs(float(local[i])) <= float(S["half"][i]) + margin for i in axes)
        gap = E["bottom"] - S["top"]
        height = (E["bottom"] >= S["bottom"] - 1e-3) and (gap <= float(tolerance_m)) and \
            (float(E["center"][2]) > float(S["center"][2]))
        ok = footprint and height
        contact = None
        if strict:
            contact = bool(live.contacts is not None and live.contacts.in_contact(
                self._shapes_of(tool, n)[1], self._shapes_of(tool, s)[1]))
            ok = ok and contact
        return ok, {"entity": n, "support": s, "center_in_support_frame": _vec3(local),
                    "support_half_extent": _vec3(S["half"]), "footprint_inside": footprint,
                    "entity_bottom_z": E["bottom"], "support_top_z": S["top"], "support_bottom_z": S["bottom"],
                    "gap_m": float(gap), "height_ok": height, "contact": contact, "strict": bool(strict)}

    def _point(self, tool: str, ref: Any, live: _Live) -> tuple[str, np.ndarray]:
        if isinstance(ref, dict) and {"x", "y", "z"} <= set(ref):
            return "point", np.array([ref["x"], ref["y"], ref["z"]], dtype=np.float64)
        if isinstance(ref, (list, tuple)) and len(ref) == 3:
            return "point", np.asarray(ref, dtype=np.float64)
        h = self._handles()
        if isinstance(ref, str) and ref in getattr(h, "regions", {}):
            region = h.regions[ref]
            origin = region.origin_now(live.body_q)
            x0, y0, x1, y1 = region.xy_ranges
            return ref, origin + np.array([(x0 + x1) / 2, (y0 + y1) / 2, region.z_range[0]])
        n = self.resolve(tool, ref)
        return n, self.obb(n, live, tool=tool)["center"]

    def _c_near(self, live: _Live, entity: str, reference: Any = None, position: Any = None,
                distance_m: float = 0.02, axes: str = "xyz"):
        tool = "sim.evaluate_condition"
        if (reference is None) == (position is None):
            raise ToolError(tool, "'near' takes exactly one of reference (an entity or region name) or position")
        n = self.resolve(tool, entity)
        p = self.obb(n, live, tool=tool)["center"]
        rname, r = self._point(tool, reference if reference is not None else position, live)
        idx = [{"x": 0, "y": 1, "z": 2}[a] for a in str(axes) if a in "xyz"] or [0, 1, 2]
        d = float(np.linalg.norm((p - r)[idx]))
        return d <= float(distance_m), {"entity": n, "reference": rname, "distance_m": d,
                                         "threshold_m": float(distance_m), "axes": "".join("xyz"[i] for i in idx),
                                         "entity_center": _vec3(p), "reference_point": _vec3(r)}

    def _c_settled(self, live: _Live, entity: str, linear_m_s: float = 0.02, angular_rad_s: float | None = None):
        n = self.resolve("sim.evaluate_condition", entity)
        h = self.handle(n)
        v = live.body_qd[int(h.body)] if int(h.body) >= 0 else np.zeros(6)
        lin, ang = float(np.linalg.norm(v[:3])), float(np.linalg.norm(v[3:6]))
        ok = lin <= float(linear_m_s) and (angular_rad_s is None or ang <= float(angular_rad_s))
        return ok, {"entity": n, "linear_m_s": lin, "angular_rad_s": ang}

    def _c_articulation(self, live: _Live, entity: str, articulation: str = "", progress: float | None = None,
                        position: float | None = None, comparison: str = "at_least", tolerance: float = 0.02):
        tool = "sim.evaluate_condition"
        if (progress is None) == (position is None):
            raise ToolError(tool, "'articulation' takes exactly one of progress (0..1) or position (m or rad)")
        n = self.resolve(tool, entity)
        s = self.articulation_state(n, self.pick_joint(tool, n, articulation), live)
        key, target = ("progress", progress) if progress is not None else ("position", position)
        value = s[key]
        if value is None:
            raise ToolError(tool, f"articulation {s['name']!r} has no finite limits; compare its position instead")
        cmp = str(comparison)
        if cmp in ("at_least", ">=", "ge"):
            ok = value >= float(target) - 1e-9
        elif cmp in ("at_most", "<=", "le"):
            ok = value <= float(target) + 1e-9
        elif cmp in ("near", "equal", "=="):
            ok = abs(value - float(target)) <= float(tolerance)
        else:
            raise ToolError(tool, "comparison must be at_least, at_most or near")
        return ok, {"entity": n, "articulation": s["name"], key: value, "target": float(target),
                    "comparison": cmp, "state": s}

    def _c_upright(self, live: _Live, entity: str, max_tilt_deg: float = 15.0):
        n = self.resolve("sim.evaluate_condition", entity)
        i, sign = self.up_axis(n, live)
        up = _mat(self.root_pose(n, live)[3:7])[:, i] * sign
        tilt = math.degrees(math.acos(float(np.clip(up[2], -1.0, 1.0))))
        return tilt <= float(max_tilt_deg), {"entity": n, "tilt_deg": tilt, "up_axis": "xyz"[i]}


def _plain(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


# --------------------------------------------------------------------------- installation
_SET_GRIP_DEFAULTS = {"preset": "", "width_m": -1.0, "object_width_m": -1.0, "squeeze_m": 0.004,
                      "fraction_closed": -1.0, "arm_id": 0, "role": "", "ramp_steps": 24, "settle_steps": 0}


def _replace(registry: Any, name: str, fn: Callable[..., Any]) -> None:
    """Re-register ``name`` with ``fn``, keeping its summary, tags and scope."""
    old = registry._tools.pop(name)
    registry.python_adapter._callables.pop(name, None)
    registry.python_adapter._requires_ctx.pop(name, None)
    registry.register_callable(name, fn, summary=old.summary, tags=tuple(old.tags), scope=old.scope)


def install(connector: Any, facade: Any, bus: Any) -> RssPrivileged:
    """Add the portable privileged tools to ``connector``'s registry (non-vision profiles only)."""
    from robosimstudio_policy_agent.refusal import ToolRefusal

    registry = connector.tool_registry
    pv = RssPrivileged(facade, bus, registry)
    connector._rss_privileged = pv

    # sim.get_object_obb: RSS's reply where it has one; the portable box where RSS refuses or the name is a phrase
    if "sim.get_object_obb" in registry and registry.get("sim.get_object_obb").transport == "python":
        native = registry.python_adapter._callables["sim.get_object_obb"]

        def get_object_obb(object_name: str, handle_frac: float = 0.0) -> dict[str, Any]:
            name = pv.resolve("sim.get_object_obb", object_name)
            try:
                return native(object_name=name, handle_frac=handle_frac)
            except ToolRefusal as exc:
                if "no grasp box" not in str(exc):
                    raise
            return pv.get_object_obb(name, handle_frac=handle_frac)

        get_object_obb.__doc__ = pv.get_object_obb.__doc__
        _replace(registry, "sim.get_object_obb", get_object_obb)
    elif "sim.get_object_obb" not in registry:
        registry.register_callable("sim.get_object_obb", pv.get_object_obb, tags=("privileged",),
                                   summary="One object's oriented bounding box (half extents) and grasp yaw [deg].")

    # sim.list_objects: every RSS field, plus the portable kind / movable / position / parts / features
    if "sim.list_objects" in registry and registry.get("sim.list_objects").transport == "python":
        native_list = registry.python_adapter._callables["sim.list_objects"]

        def list_objects() -> dict[str, Any]:
            return pv.list_objects_extra(native_list())

        _replace(registry, "sim.list_objects", list_objects)

    # robot.set_grip: also takes the portable `fraction` (1 open .. 0 closed); unchanged otherwise
    if "robot.set_grip" in registry and registry.get("robot.set_grip").transport == "python":
        native_grip = registry.python_adapter._callables["robot.set_grip"]
        params = inspect.signature(native_grip).parameters
        defaults = {k: p.default for k, p in params.items()}
        if defaults == _SET_GRIP_DEFAULTS:
            def set_grip(fraction: float | None = None, preset: str = "", width_m: float = -1.0,
                         object_width_m: float = -1.0, squeeze_m: float = 0.004, fraction_closed: float = -1.0,
                         arm_id: int = 0, role: str = "", ramp_steps: int = 24,
                         settle_steps: int = 0) -> dict[str, Any]:
                if fraction is not None:
                    if preset or width_m >= 0.0 or object_width_m >= 0.0 or fraction_closed >= 0.0:
                        raise ValueError("give exactly one of fraction, preset, width_m, object_width_m, "
                                         "fraction_closed")
                    fraction_closed = 1.0 - float(np.clip(float(fraction), 0.0, 1.0))
                return native_grip(preset=preset, width_m=width_m, object_width_m=object_width_m,
                                   squeeze_m=squeeze_m, fraction_closed=fraction_closed, arm_id=arm_id, role=role,
                                   ramp_steps=ramp_steps, settle_steps=settle_steps)

            set_grip.__doc__ = (native_grip.__doc__ or "") + (
                "\n\n``fraction`` (portable spelling): open fraction, 1.0 open .. 0.0 closed; "
                "the same as ``fraction_closed = 1 - fraction``.")
            _replace(registry, "robot.set_grip", set_grip)

    # sim.check_grasp: RSS's answer where it says held; otherwise the contact-and-squeeze test
    # (grasp_state), whose opening direction comes from the finger geometry rather than an assumed finger-body
    # axis. Same arguments and the same {object_name, held}; the measurement rides along as extra fields.
    if "sim.check_grasp" in registry and registry.get("sim.check_grasp").transport == "python" \
            and os.environ.get("RSS_CHECKGRASP_V2", "1") != "0":
        native_grasp = registry.python_adapter._callables["sim.check_grasp"]
        if list(inspect.signature(native_grasp).parameters) == ["object_name", "arm", "max_angle"]:
            def check_grasp(object_name: str, arm: str = "", max_angle: float = 80.0) -> dict[str, Any]:
                reply = native_grasp(object_name=object_name, arm=arm, max_angle=max_angle)
                if not isinstance(reply, dict):
                    return reply
                try:
                    state = pv.grasp_state(object_name, arm=arm, max_angle=max_angle)
                except Exception as exc:  # noqa: BLE001 - the measurement never costs RSS's answer
                    return {**reply, "contact_test_error": f"{type(exc).__name__}: {exc}"}
                contact_held = bool(state.pop("held"))
                return {**reply, "held": bool(reply.get("held")) or contact_held, **state}

            check_grasp.__doc__ = (native_grasp.__doc__ or "") + (
                "\n\nHere ``held`` is also true when both finger sides touch the object, the object "
                "pushes each side outwards (within ``max_angle`` of that side's opening direction, measured from "
                "the finger geometry) and the jaw is not fully closed. Extra fields: ``arm``, "
                "``fingers_in_contact``, ``sides`` (impulse, angle per side), ``grip_open_fraction`` (1 open .. 0 "
                "closed), ``fully_closed``, ``lifted`` (the robot alone supports the object), ``also_touching`` "
                "(what else is in contact with it).")
            _replace(registry, "sim.check_grasp", check_grasp)

    new = [
        ("sim.get_part_obb", pv.get_part_obb,
         "One named part (sub-body) of an object as an oriented bounding box, with the parent's name."),
        ("sim.list_features", pv.list_features, "The labelled geometric features (shapes, shape families) of one entity."),
        ("sim.get_feature", pv.get_feature,
         "One exact feature as a SceneFeature, with a FunctionalFeature for a declared semantic kind."),
        ("sim.get_entity_state", pv.get_entity_state,
         "One entity as a SceneEntity: pose, OBB, velocity, kind, movable, parts, features, articulations."),
        ("sim.list_articulations", pv.list_articulations,
         "Every prismatic/revolute DOF of one entity (or the scene): axis, pivot, limits, position, progress."),
        ("sim.get_articulation", pv.get_articulation,
         "One scalar articulation's live state: kind, world axis and pivot, limits, position, progress."),
        ("sim.get_object_joints", pv.get_object_joints,
         "Joint positions and limits of an articulated object (drawer slide, scissors hinge, ...)."),
        ("sim.evaluate_condition", pv.evaluate_condition,
         "Evaluate one relation condition (holding/touching/inside/on/near/settled/articulation/upright/"
         "success, combined with all/any/not) on the live state."),
        ("sim.get_success", pv.get_success, "The task's own success check right now, and the step count."),
    ]
    for name, fn, summary in new:
        if name not in registry:
            registry.register_callable(name, fn, summary=summary, tags=("privileged",))
    return pv
