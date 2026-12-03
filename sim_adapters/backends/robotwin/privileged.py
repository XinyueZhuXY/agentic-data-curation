"""Read-only privileged ``sim.*`` tools for the RoboTwin 2.0 connector (graph profiles ``privileged`` and ``hybrid``).

``register`` adds the shared tools of sim_adapters/privileged_spec.py (implementation: sim_adapters/privileged.py,
over the `RoboTwinScene` provider below) and ``sim.get_object_joints``.

Privileged code prefers vision and may read privileged simulator state only where vision fails. ``connector.build(..., privileged=True)`` registers
these tools; the runtime builds the connector with ``privileged=False`` under the ``vision`` profile, so the vision
surface is exactly what it was (no sim.* tool registered, plus the runtime's filter and call guard).

Return formats follow graph-as-policy's portable privileged surface (``sim.list_objects`` / ``sim.get_object_pose``
/ ``sim.get_object_obb``). Objects are the task's Actor attributes (the names
``rt_common.object_poses`` lists, e.g. ``bottle1``). Every tool only reads; none steps the simulator. Poses are
world frame (z up, table top z = 0.74 m); quaternions are xyzw in the outputs.
"""
from __future__ import annotations

import math
import re
from typing import Any

import numpy as np

_WORDS = re.compile(r"[a-z0-9]+")
FRAME = "world (z up, table top z = 0.74 m, aloha-agilex arm bases near y = -0.65 facing +y)"


def _vec3(v: Any) -> dict[str, float]:
    a = np.asarray(v, dtype=np.float64).reshape(-1)
    return {k: float(a[i]) for i, k in enumerate("xyz")}


def _xyzw(wxyz: Any) -> dict[str, float]:
    w, x, y, z = (float(c) for c in wxyz)
    return {"x": x, "y": y, "z": z, "w": w}


def _tokens(s: str) -> set[str]:
    return set(_WORDS.findall(str(s).lower()))


def _quat2mat(wxyz: Any) -> np.ndarray:
    import transforms3d as t3d
    return t3d.quaternions.quat2mat(np.asarray(wxyz, dtype=np.float64))


def _shape_points(shape: Any) -> np.ndarray | None:
    """Points spanning one PhysX collision shape, in the shape's own frame."""
    import sapien
    px = sapien.physx
    if isinstance(shape, px.PhysxCollisionShapeBox):
        h = np.asarray(shape.half_size, dtype=np.float64)
        return np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * h
    if isinstance(shape, px.PhysxCollisionShapeConvexMesh):
        return np.asarray(shape.vertices, dtype=np.float64) * np.asarray(shape.scale, dtype=np.float64)
    if isinstance(shape, px.PhysxCollisionShapeTriangleMesh):
        return np.asarray(shape.vertices, dtype=np.float64) * np.asarray(shape.scale, dtype=np.float64)
    if isinstance(shape, px.PhysxCollisionShapeSphere):
        r = float(shape.radius)
        return np.array([[sx, sy, sz] for sx in (-r, r) for sy in (-r, r) for sz in (-r, r)])
    if isinstance(shape, px.PhysxCollisionShapeCapsule):          # axis = shape x
        r, h = float(shape.radius), float(shape.half_length)
        return np.array([[sx, sy, sz] for sx in (-(h + r), h + r) for sy in (-r, r) for sz in (-r, r)])
    if isinstance(shape, px.PhysxCollisionShapeCylinder):         # axis = shape x
        r, h = float(shape.radius), float(shape.half_length)
        return np.array([[sx, sy, sz] for sx in (-h, h) for sy in (-r, r) for sz in (-r, r)])
    return None


class RoboTwinPrivileged:
    """Scene provider over the task instance's Actor attributes (what Episode.privileged() reads)."""

    def __init__(self, episode: Any) -> None:
        self.ep = episode
        self._up: dict[str, int] = {}
        self._up_sign: dict[str, float] = {}
        self._start_q: dict[str, np.ndarray] = {}

    # -------------------------------------------------------------- provider
    SCENE = ("wall", "table")          # Base_Task's own scenery, not task objects

    def actors(self) -> dict[str, Any]:
        """Task objects of the task instance: Actor attributes, lists of Actors (place_bread_basket's `bread` ->
        `bread_0`, `bread_1`) and bare sapien Entities (visual-only markers such as stamp_seal's `target`)."""
        import sapien
        from envs.utils.actor_utils import Actor
        out: dict[str, Any] = {}
        for k, v in vars(self.ep.env).items():
            if k in self.SCENE:
                continue
            if isinstance(v, Actor):
                out[k] = v
            elif isinstance(v, sapien.Entity):
                out[k] = _EntityActor(v)
            elif isinstance(v, (list, tuple)) and v and all(isinstance(a, Actor) for a in v):
                out.update({f"{k}_{i}": a for i, a in enumerate(v)})
        return out

    def up_axis(self, name: str) -> int:
        """Index of the object's own axis that pointed up when the scene was set up (RoboTwin models are y-up)."""
        if name not in self._up:
            q = self.pose(name)[1]
            self._start_q[name] = np.asarray(q, dtype=np.float64)
            R = _quat2mat(q)
            self._up[name] = int(np.argmax(np.abs(R[2, :])))
            self._up_sign[name] = float(np.sign(R[2, self._up[name]]) or 1.0)
        return self._up[name]

    def names(self) -> list[str]:
        return list(self.actors())

    def resolve(self, tool: str, name: str) -> str:
        from gap_core.errors import ToolError
        names = self.names()
        if name in names:
            return name
        low = {n.lower(): n for n in names}
        if str(name).lower() in low:
            return low[str(name).lower()]
        want = _tokens(name)
        hits = [n for n in names if want and want <= _tokens(n)]
        if len(hits) == 1:
            return hits[0]
        entity = {n: self.actors()[n].get_name() for n in names}      # e.g. "001_bottle"
        hits = [n for n, e in entity.items() if str(name).lower() == str(e).lower() or (want and want <= _tokens(e))]
        if len(hits) == 1:
            return hits[0]
        raise ToolError(tool, f"could not resolve {name!r}; scene objects: {names} (entities {entity})")

    def pose(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        p = self.actors()[name].get_pose()
        return np.asarray(p.p, dtype=np.float64), np.asarray(p.q, dtype=np.float64)    # position, wxyz

    def local_box(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """Axis-aligned box of the object's collision geometry in the object's own frame (min, max)."""
        actor = self.actors()[name]
        root = actor.get_pose()
        root_inv = np.linalg.inv(root.to_transformation_matrix())
        pts: list[np.ndarray] = []
        obj = actor.actor
        bodies: list[tuple[Any, Any]] = []
        if hasattr(obj, "get_links"):                                  # articulation: every link, in root frame
            bodies = [(link, link.get_pose()) for link in obj.get_links()]
        else:
            bodies = [(c, obj.get_pose()) for c in obj.get_components() if hasattr(c, "get_collision_shapes")]
        for body, body_pose in bodies:
            body_m = body_pose.to_transformation_matrix()
            for shape in body.get_collision_shapes():
                local = _shape_points(shape)
                if local is None or len(local) == 0:
                    continue
                m = root_inv @ body_m @ shape.get_local_pose().to_transformation_matrix()
                pts.append(local @ m[:3, :3].T + m[:3, 3])
        if not pts and not hasattr(obj, "get_links"):                  # visual-only entity: its render boxes
            for c in obj.get_components():
                for shape in getattr(c, "render_shapes", None) or []:
                    h = getattr(shape, "half_size", None)
                    if h is None:
                        continue
                    local = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * np.asarray(h)
                    m = shape.get_local_pose().to_transformation_matrix()
                    pts.append(local @ m[:3, :3].T + m[:3, 3])
        if pts:
            allp = np.concatenate(pts)
            return allp.min(0), allp.max(0)
        cfg = getattr(actor, "config", None) or {}
        if "extents" in cfg:                                           # RoboTwin model_data.json (mesh units x scale)
            scale = np.asarray(cfg.get("scale", [1, 1, 1]), dtype=np.float64).reshape(-1)
            c = np.asarray(cfg.get("center", [0, 0, 0]), dtype=np.float64) * scale
            h = np.asarray(cfg["extents"], dtype=np.float64) * scale / 2.0
            return c - h, c + h
        from gap_core.errors import ToolError
        raise ToolError("sim.get_object_obb", f"{name}: no collision geometry or extents found")

    # -------------------------------------------------------------- tools
    def list_objects(self) -> dict[str, Any]:
        objs = []
        for n, a in self.actors().items():
            p, _ = self.pose(n)
            objs.append({"name": n, "entity": str(a.get_name()), "kind": "articulation" if hasattr(a.actor, "get_links")
                         else "object", "movable": True, "position": _vec3(p), "parts": [], "features": []})
        return {"objects": objs, "frame": "world", "frame_convention": FRAME, "source": "privileged"}

    def get_object_pose(self, object_name: str) -> dict[str, Any]:
        n = self.resolve("sim.get_object_pose", object_name)
        p, q = self.pose(n)
        i = self.up_axis(n)
        up = _quat2mat(q)[:, i] * self._up_sign[n]
        return {"name": n, "pose": {"position": _vec3(p), "rotation": _xyzw(q)},
                "tilt_deg": round(math.degrees(math.acos(float(np.clip(up[2], -1, 1)))), 2),
                "up_axis": "xyz"[i] + ("" if self._up_sign[n] > 0 else " (negative)"),
                "frame": "world", "frame_convention": FRAME, "source": "privileged"}

    def get_object_obb(self, object_name: str, handle_frac: float = 0.0) -> dict[str, Any]:
        del handle_frac
        n = self.resolve("sim.get_object_obb", object_name)
        p, q = self.pose(n)
        lo, hi = self.local_box(n)
        R = _quat2mat(q)
        center = p + R @ ((lo + hi) / 2.0)
        half = (hi - lo) / 2.0
        horiz = [i for i in range(3) if i != self.up_axis(n)]            # axes other than the spawn-up axis
        long_i = max(horiz, key=lambda i: float(half[i]))
        axis = R[:, long_i]
        return {"name": n,
                "obb": {"center": _vec3(center), "extent": _vec3(half), "orientation": _xyzw(q)},
                "grasp_yaw": math.degrees(math.atan2(float(axis[1]), float(axis[0]))),
                "note": "extent = half sizes along the object's own x, y, z axes (orientation); from its collision "
                        "geometry",
                "frame": "world", "frame_convention": FRAME, "source": "privileged"}

    def get_object_joints(self, object_name: str) -> dict[str, Any]:
        """Joint positions and limits of an articulated object (e.g. a switch, a pot lid)."""
        from gap_core.errors import ToolError
        n = self.resolve("sim.get_object_joints", object_name)
        art = self.actors()[n].actor
        if not hasattr(art, "get_active_joints"):
            raise ToolError("sim.get_object_joints", f"{n} is a rigid object, not an articulation")
        joints = art.get_active_joints()
        qpos = np.asarray(art.get_qpos(), dtype=np.float64).reshape(-1)
        return {"name": n, "joints": [{"name": j.get_name(), "position": float(qpos[i]),
                                       "limits": [float(v) for v in np.asarray(j.get_limits()).reshape(-1)[:2]]}
                                      for i, j in enumerate(joints)],
                "source": "privileged"}

    def get_success(self) -> dict[str, Any]:
        return {"success": bool(self.ep.success()), "frames": int(self.ep.frames), "source": "privileged"}


class _EntityActor:
    """A bare sapien Entity (visual-only marker) seen through the Actor calls the tools use."""

    def __init__(self, entity: Any) -> None:
        self.actor = entity
        self.config = {}

    def get_pose(self):
        return self.actor.get_pose()

    def get_name(self):
        return self.actor.get_name()


class RoboTwinScene:
    """The scene provider of the shared privileged tools (sim_adapters/privileged.py) over one RoboTwin episode."""

    frame_convention = FRAME

    def __init__(self, pv: RoboTwinPrivileged) -> None:
        self.pv = pv
        self.ep = pv.ep

    # entities ---------------------------------------------------------------------------------------------
    def names(self) -> list[str]:
        return self.pv.names()

    def _articulation(self, name: str) -> Any:
        obj = self.pv.actors()[name].actor
        return obj if hasattr(obj, "get_active_joints") else None

    def movable(self, name: str) -> bool:
        actor = self.pv.actors()[name]
        if isinstance(actor, _EntityActor) or self._articulation(name) is not None:
            return False
        rigid = [c for c in actor.actor.get_components() if hasattr(c, "get_collision_shapes")]
        return bool(rigid) and not any(bool(getattr(c, "kinematic", False)) for c in rigid) and \
            any(type(c).__name__ == "PhysxRigidDynamicComponent" for c in rigid)

    def pose(self, name: str):
        return self.pv.pose(name)

    def box(self, name: str):
        p, q = self.pv.pose(name)
        lo, hi = self.pv.local_box(name)
        return p + _quat2mat(q) @ ((lo + hi) / 2.0), (hi - lo) / 2.0, np.asarray(q, dtype=np.float64)

    def start_orientation(self, name: str):
        self.pv.up_axis(name)                       # the orientation recorded when the scene was set up
        return self.pv._start_q.get(name)

    # parts (links of an articulated object), features, articulations ----------------------------------------
    def _links(self, name: str) -> dict[str, Any]:
        art = self._articulation(name)
        return {link.get_name(): link for link in art.get_links()} if art is not None else {}

    def parts(self, name: str) -> list[str]:
        """The links of an articulated object that have collision geometry."""
        links = {n: link for n, link in self._links(name).items() if link.get_collision_shapes()}
        return list(links) if len(self._links(name)) > 1 else []

    def part_box(self, name: str, part: str):
        from sim_adapters.backends.sapien_geometry import world_points
        from sim_adapters.privileged import box_of_points
        link = self._links(name)[part]
        T = link.get_pose().to_transformation_matrix()
        pts = world_points([(link, T)])
        if pts is None:
            return None
        return box_of_points(pts, np.asarray(link.get_pose().q, dtype=np.float64))

    def articulations(self, name: str) -> list[str]:
        art = self._articulation(name)
        if art is None:
            return []
        return [j.get_name() for j in art.get_active_joints() if str(j.type) in ("prismatic", "revolute",
                                                                                   "revolute_unwrapped")]

    def articulation(self, name: str, articulation: str) -> dict[str, Any]:
        art = self._articulation(name)
        joints = art.get_active_joints()
        index = [j.get_name() for j in joints].index(articulation)
        joint = joints[index]
        T = joint.get_global_pose().to_transformation_matrix()       # a SAPIEN joint moves along its frame's x axis
        limits = np.asarray(joint.get_limits(), dtype=np.float64).reshape(-1)[:2]
        qvel = np.asarray(art.get_qvel(), dtype=np.float64).reshape(-1)
        parent = joint.get_parent_link()
        return {"kind": "prismatic" if str(joint.type) == "prismatic" else "revolute", "axis": T[:3, 0],
                "pivot": T[:3, 3], "position": float(np.asarray(art.get_qpos()).reshape(-1)[index]),
                "velocity": float(qvel[index]) if index < len(qvel) else None,
                "lower": float(limits[0]), "upper": float(limits[1]),
                "parent": parent.get_name() if parent is not None else name, "child": joint.get_child_link().get_name()}

    # dynamics and contacts --------------------------------------------------------------------------------
    def velocity(self, name: str):
        actor = self.pv.actors()[name]
        art = self._articulation(name)
        comps = ([art.get_links()[0]] if art is not None else
                 [c for c in actor.actor.get_components() if hasattr(c, "get_linear_velocity")])
        for c in comps:
            try:
                return (np.asarray(c.get_linear_velocity(), dtype=np.float64),
                        np.asarray(c.get_angular_velocity(), dtype=np.float64))
            except Exception:  # noqa: BLE001 - a static or kinematic body
                continue
        return np.zeros(3), np.zeros(3)

    def _robot(self) -> Any:
        return self.ep.env.robot

    def _entities(self, who: str) -> set[Any]:
        if who == "robot":
            robot = self._robot()
            return {link.entity for art in {robot.left_entity, robot.right_entity} for link in art.get_links()}
        actor = self.pv.actors()[who]
        art = self._articulation(who)
        return {link.entity for link in art.get_links()} if art is not None else {actor.actor}

    def _contacts(self) -> list[tuple[Any, Any]]:
        from sim_adapters.backends.sapien_geometry import contact_entities
        scene = self.ep.env.scene
        return contact_entities(getattr(scene, "physx_system", scene))

    def touching(self, a: str, b: str | None) -> bool:
        ea = self._entities(a)
        eb = self._entities(b) if b else None
        for x, y in self._contacts():
            for p, q in ((x, y), (y, x)):
                if p in ea and q not in ea and (eb is None or q in eb):
                    return True
        return False

    def arms(self) -> list[str]:
        return ["left", "right"]

    def holding(self, name: str, arm: str = "") -> dict[str, bool]:
        robot = self._robot()
        target = self._entities(name)
        touched = {p for x, y in self._contacts() for p, q in ((x, y), (y, x)) if q in target}
        out = {}
        for side, gripper in (("left", robot.left_gripper), ("right", robot.right_gripper)):
            fingers = {g[0].get_child_link().entity for g in gripper}
            out[side] = len(fingers) >= 2 and len(fingers & touched) >= 2
        return out

    # the task ---------------------------------------------------------------------------------------------
    def success(self) -> bool:
        return bool(self.ep.success())

    def step(self) -> int:
        return int(self.ep.frames)

    def success_detail(self) -> dict[str, Any]:
        return {}

    def extra_condition(self, head: str, args: Any):
        return None

    # the defaults of sim_adapters.privileged.SceneProvider for what RoboTwin does not label
    def features(self, name: str) -> list[str]:
        return self.parts(name)

    def feature_box(self, name: str, feature: str):
        return self.part_box(name, feature)


def register(connector: Any, rc) -> None:
    """Register the shared read-only privileged tools (sim_adapters/privileged_spec.py) and `sim.get_object_joints`
    through the connector's serializing wrapper ``rc``."""
    from sim_adapters.privileged import PrivilegedTools
    from sim_adapters.privileged_spec import TOOLS

    pv = RoboTwinPrivileged(connector.episode)
    connector._privileged = pv
    for name in pv.names():                    # remember each object's up axis at build time (scene just set up)
        try:
            pv.up_axis(name)
        except Exception:  # noqa: BLE001
            pass
    tools = PrivilegedTools(RoboTwinScene(pv))  # type: ignore[arg-type]
    tools.remember_start()
    connector._privileged_tools = tools
    for name, fn in tools.functions().items():
        rc(name, fn, TOOLS[name]["summary"])
    rc("sim.get_object_joints", pv.get_object_joints,
       "Privileged: joint positions and limits of an articulated object (switch, pot, ...).")
