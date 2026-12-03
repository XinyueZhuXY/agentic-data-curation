"""The shared privileged `sim.*` tools (`sim_adapters/privileged_spec.py`), implemented once for every backend.

A backend supplies a `SceneProvider`: a few read-only questions about its live simulator (the entities, their poses
and collision boxes, parts, features, articulations, velocities, contacts, grasps and the task's success check).
`PrivilegedTools` turns them into the eleven spec tools with the same arguments, results and semantics everywhere,
and `register` adds them to a GaP tool registry. Nothing here steps, resets or edits a simulator.

Standard library, numpy and `gap_core.errors` only, so every simulator interpreter with the release installed can
import it.
"""

from __future__ import annotations

import inspect
import math
import re
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from sim_adapters.privileged_spec import CONDITION_HEADS, TOOLS

SOURCE = "privileged"
_WORD_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset({"the", "a", "an", "of", "on", "in", "to", "and"})
_CORNERS = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=np.float64)
_ROBOT_WORDS = ("robot", "robots", "arm", "arms", "hand", "hands", "gripper", "grippers")


def _tool_error(tool: str, detail: str) -> Exception:
    try:
        from gap_core.errors import ToolError
    except ImportError:              # unit tests without GaP
        return ValueError(f"{tool}: {detail}")
    return ToolError(tool, detail)


# --------------------------------------------------------------------------- small helpers
def vec3(v: Any) -> dict[str, float]:
    a = np.asarray(v, dtype=np.float64).reshape(-1)
    return {"x": float(a[0]), "y": float(a[1]), "z": float(a[2])}


def quat_xyzw(q_wxyz: Any) -> dict[str, float]:
    w, x, y, z = (float(c) for c in np.asarray(q_wxyz, dtype=np.float64).reshape(-1)[:4])
    return {"x": x, "y": y, "z": z, "w": w}


def rotmat(q_wxyz: Any) -> np.ndarray:
    w, x, y, z = (float(c) for c in np.asarray(q_wxyz, dtype=np.float64).reshape(-1)[:4])
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def mat_to_wxyz(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> unit quaternion (w, x, y, z), w >= 0."""
    R = np.asarray(R, dtype=np.float64)
    t = float(np.trace(R))
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    q = np.asarray(q, dtype=np.float64)
    q /= np.linalg.norm(q) or 1.0
    return q if q[0] >= 0 else -q


def box_of_points(points: np.ndarray, q_wxyz: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The box, oriented by `q_wxyz`, around world `points`: (center, half extents, q_wxyz)."""
    R = rotmat(q_wxyz)
    local = np.asarray(points, dtype=np.float64) @ R
    lo, hi = local.min(0), local.max(0)
    return R @ ((lo + hi) / 2.0), (hi - lo) / 2.0, np.asarray(q_wxyz, dtype=np.float64)


def fold_yaw(deg: float) -> float:
    while deg > 90.0:
        deg -= 180.0
    while deg <= -90.0:
        deg += 180.0
    return deg


def _words(text: str) -> list[str]:
    return [w for w in _WORD_RE.findall(text) if w not in _STOPWORDS]


def pick(tool: str, want: Any, names: Sequence[str], context: str) -> str:
    """The one name in `names` that `want` refers to: exact, case-insensitive, substring either way, then the most
    shared words; every tier needs a unique winner. Ambiguous or unknown names raise with the vocabulary."""
    names = list(names)
    if not want and want != 0:
        raise _tool_error(tool, f"name required; {context} are {sorted(names)}")
    want = str(want)
    if want in names:
        return want
    lowered = {n.lower(): n for n in names}
    if want.lower() in lowered:
        return lowered[want.lower()]
    low = want.lower()
    tiers = [[n for n in names if low in n.lower()], [n for n in names if n.lower() in low]]
    words = set(_words(low))
    if words:
        overlap = {n: len(words & set(_words(n.lower()))) for n in names}
        best = max(overlap.values(), default=0)
        if best:
            tiers.append([n for n, c in overlap.items() if c == best])
    for hits in tiers:
        if len(hits) == 1:
            return hits[0]
        if len(hits) > 1:
            raise _tool_error(tool, f"{want!r} matches {sorted(hits)}; name one of them exactly")
    raise _tool_error(tool, f"nothing named {want!r}; {context} are {sorted(names)}")


def plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


# --------------------------------------------------------------------------- the provider interface
Box = tuple[np.ndarray, np.ndarray, np.ndarray]          # center, half extents, orientation (w, x, y, z)


class SceneProvider:
    """What a backend answers about its live scene. World frame = the connector's world frame.

    Required: `names`, `movable`, `pose`, `box`, `success`, `step`. The rest have defaults that report "none"
    (no parts, features, articulations), or None for "this simulator cannot say" (velocity, contacts, grasps): a
    condition that needs an unavailable answer raises instead of guessing.
    """

    frame_convention = "connector_world"

    # entities ------------------------------------------------------------------------------------------
    def names(self) -> list[str]:
        raise NotImplementedError

    def movable(self, name: str) -> bool:
        raise NotImplementedError

    def pose(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """The entity's root pose: position, quaternion (w, x, y, z)."""
        raise NotImplementedError

    def box(self, name: str) -> Box:
        """The OBB of the entity's collision geometry."""
        raise NotImplementedError

    def start_orientation(self, name: str) -> np.ndarray | None:
        """The box orientation (w, x, y, z) when the episode started, when the backend kept it (else the first
        one `PrivilegedTools` saw)."""
        return None

    # parts, features, articulations -------------------------------------------------------------------------
    def parts(self, name: str) -> list[str]:
        return []

    def part_box(self, name: str, part: str) -> Box | None:
        return None

    def features(self, name: str) -> list[str]:
        return self.parts(name)

    def feature_box(self, name: str, feature: str) -> Box | None:
        return self.part_box(name, feature)

    def articulations(self, name: str) -> list[str]:
        return []

    def articulation(self, name: str, articulation: str) -> dict[str, Any]:
        """kind ("prismatic" | "revolute"), axis, pivot (world), position, velocity, lower, upper (None when
        unlimited), parent, child."""
        raise KeyError(articulation)

    # dynamics and contacts ----------------------------------------------------------------------------------
    def velocity(self, name: str) -> tuple[np.ndarray, np.ndarray] | None:
        """Linear and angular velocity of the entity's root body."""
        return None

    def touching(self, a: str, b: str | None) -> bool | None:
        """Whether entity `a` touches entity `b` (any body when None); "robot" names every robot link."""
        return None

    def arms(self) -> list[str]:
        return []

    def holding(self, name: str, arm: str = "") -> dict[str, bool] | None:
        """arm -> whether that arm grasps the entity (both fingers in contact)."""
        return None

    # the task ------------------------------------------------------------------------------------------
    def success(self) -> bool:
        raise NotImplementedError

    def step(self) -> int:
        raise NotImplementedError

    def success_detail(self) -> dict[str, Any]:
        return {}

    def extra_condition(self, head: str, args: Any) -> tuple[bool, dict[str, Any]] | None:
        """A backend's own condition heads beyond the spec; None for an unknown head."""
        return None


# --------------------------------------------------------------------------- the tools
class PrivilegedTools:
    """The eleven spec tools over one `SceneProvider`."""

    def __init__(self, provider: SceneProvider) -> None:
        self.p = provider
        self._start: dict[str, np.ndarray] = {}

    # ----------------------------------------------------------------- shared pieces
    def resolve(self, tool: str, name: Any) -> str:
        return pick(tool, name, self.p.names(), "scene entities")

    def remember_start(self) -> None:
        """Record every entity's box orientation now (call right after the episode's reset)."""
        self._start.clear()
        for name in self.p.names():
            try:
                self._start_orientation(name)
            except Exception:  # noqa: BLE001 - an entity without geometry has no up axis
                pass

    def _start_orientation(self, name: str) -> np.ndarray:
        if name not in self._start:
            q = self.p.start_orientation(name)
            self._start[name] = np.asarray(q if q is not None else self.p.box(name)[2], dtype=np.float64)
        return self._start[name]

    def up_axis(self, name: str) -> tuple[int, float]:
        """The entity's own box axis that pointed most nearly up when the episode started, and its sign."""
        R0 = rotmat(self._start_orientation(name))
        i = int(np.argmax(np.abs(R0[2, :])))
        return i, float(np.sign(R0[2, i]) or 1.0)

    def kind(self, name: str) -> str:
        if self.p.movable(name):
            return "object"
        return "articulation" if self.p.articulations(name) else "fixture"

    def _grasp_yaw(self, name: str, half: np.ndarray, q: np.ndarray, up: int | None = None) -> float:
        R = rotmat(q)
        if up is None:
            up = int(np.argmax(np.abs(R[2, :])))
        horizontal = [i for i in range(3) if i != up]
        long_axis = max(horizontal, key=lambda i: float(half[i]))
        d = R[:, long_axis]
        return fold_yaw(math.degrees(math.atan2(float(d[1]), float(d[0]))))

    def _box(self, tool: str, name: str) -> Box:
        try:
            box = self.p.box(name)
        except (KeyError, ValueError) as error:
            raise _tool_error(tool, f"{name!r} has no collision geometry to box ({error})") from None
        if box is None:
            raise _tool_error(tool, f"{name!r} has no collision geometry to box")
        return tuple(np.asarray(v, dtype=np.float64) for v in box)  # type: ignore[return-value]

    def _obb(self, center, half, q) -> dict[str, Any]:
        return {"center": vec3(center), "extent": vec3(half), "orientation": quat_xyzw(q)}

    def _frame(self) -> dict[str, str]:
        return {"frame": "world", "frame_convention": self.p.frame_convention}

    def _articulation_state(self, name: str, articulation: str) -> dict[str, Any]:
        raw = dict(self.p.articulation(name, articulation))
        kind = str(raw["kind"])
        lower, upper = raw.get("lower"), raw.get("upper")
        finite = (lower is not None and upper is not None and math.isfinite(float(lower))
                  and math.isfinite(float(upper)) and float(upper) - float(lower) > 1e-12
                  and abs(float(lower)) < 1e5 and abs(float(upper)) < 1e5)
        position = float(raw["position"])
        axis = np.asarray(raw["axis"], dtype=np.float64)
        axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
        velocity = raw.get("velocity")
        return {"name": articulation, "entity": name, "parent": str(raw.get("parent", name)),
                "child": str(raw.get("child", articulation)), "kind": kind, "axis": vec3(axis),
                "pivot": vec3(raw["pivot"]), "position": position,
                "velocity": None if velocity is None else float(velocity),
                "lower": float(lower) if finite else None, "upper": float(upper) if finite else None,
                "progress": (position - float(lower)) / (float(upper) - float(lower)) if finite else None,
                "units": "m" if kind == "prismatic" else "rad", **self._frame(), "source": SOURCE}

    def _pick_articulation(self, tool: str, name: str, articulation: str) -> str:
        names = self.p.articulations(name)
        if not names:
            raise _tool_error(tool, f"{name!r} has no prismatic or revolute joint")
        if not articulation:
            if len(names) == 1:
                return names[0]
            raise _tool_error(tool, f"{name!r} has several articulations {sorted(names)}; name one")
        return pick(tool, articulation, names, f"articulations of {name!r}")

    # ----------------------------------------------------------------- the tools
    def list_objects(self) -> dict[str, Any]:
        rows = []
        for name in self.p.names():
            position, _ = self.p.pose(name)
            rows.append({"name": name, "kind": self.kind(name), "movable": bool(self.p.movable(name)),
                         "position": vec3(position), "parts": list(self.p.parts(name)),
                         "features": list(self.p.features(name))})
        return {"objects": rows, **self._frame(), "source": SOURCE}

    def get_object_pose(self, object_name: str) -> dict[str, Any]:
        name = self.resolve("sim.get_object_pose", object_name)
        position, q = self.p.pose(name)
        return {"name": name, "pose": {"position": vec3(position), "rotation": quat_xyzw(q)}, **self._frame(),
                "source": SOURCE}

    def get_object_obb(self, object_name: str) -> dict[str, Any]:
        tool = "sim.get_object_obb"
        name = self.resolve(tool, object_name)
        center, half, q = self._box(tool, name)
        up, _ = self.up_axis(name)
        return {"name": name, "obb": self._obb(center, half, q), "grasp_yaw": self._grasp_yaw(name, half, q, up),
                "up_axis": "xyz"[up], **self._frame(), "source": SOURCE}

    def get_part_obb(self, object_name: str, part_name: str) -> dict[str, Any]:
        tool = "sim.get_part_obb"
        name = self.resolve(tool, object_name)
        parts = self.p.parts(name)
        if not parts:
            raise _tool_error(tool, f"{name!r} is a single rigid body with no parts; use sim.get_object_obb")
        part = pick(tool, part_name, parts, f"parts of {name!r}")
        box = self.p.part_box(name, part)
        if box is None:
            raise _tool_error(tool, f"part {part!r} of {name!r} has no geometry")
        center, half, q = (np.asarray(v, dtype=np.float64) for v in box)
        return {"name": part, "parent": name, "object": name, "obb": self._obb(center, half, q),
                "grasp_yaw": self._grasp_yaw(part, half, q), **self._frame(), "source": SOURCE}

    def list_features(self, entity: str) -> dict[str, Any]:
        name = self.resolve("sim.list_features", entity)
        return {"entity": name, "features": list(self.p.features(name)), "source": SOURCE}

    def get_feature(self, entity: str, feature: str, kind: str = "part", axis: str = "long", axis_sign: int = 1,
                    radius_inner: float = 0.0, insertion_depth: float = 0.0) -> dict[str, Any]:
        tool = "sim.get_feature"
        name = self.resolve(tool, entity)
        names = self.p.features(name)
        if not names:
            raise _tool_error(tool, f"{name!r} has no named features")
        selected = pick(tool, feature, names, f"features of {name!r}")
        box = self.p.feature_box(name, selected)
        if box is None:
            raise _tool_error(tool, f"feature {selected!r} of {name!r} has no live geometry")
        center, half, q = (np.asarray(v, dtype=np.float64) for v in box)
        pose = {"position": vec3(center), "rotation": quat_xyzw(q)}
        payload: dict[str, Any] = {"name": selected, "parent": name, "kind": kind, "pose": pose,
                                   "obb": self._obb(center, half, q), "frame": "world", "source": SOURCE,
                                   "backend_id": selected}
        semantic = "shaft" if kind == "handle" else kind
        if semantic in {"loop", "shaft", "tip", "aperture", "surface", "region"}:
            if semantic in {"loop", "aperture"} and radius_inner <= 0.0:
                raise _tool_error(tool, f"{semantic} requires radius_inner from task metadata")
            if axis in {"x", "y", "z"}:
                index = {"x": 0, "y": 1, "z": 2}[axis]
            elif axis == "long":
                index = int(np.argmax(half))
            elif axis == "short":
                index = int(np.argmin(half))
            else:
                raise _tool_error(tool, "axis must be x, y, z, long, or short")
            direction = rotmat(q)[:, index] * (1.0 if axis_sign >= 0 else -1.0)
            other = [float(half[i]) for i in range(3) if i != index]
            functional: dict[str, Any] = {"kind": semantic, "pose": pose, "axis": vec3(direction),
                                          "description": f"privileged feature {selected} of {name}",
                                          "confidence": 1.0, "fit_quality": 1.0}
            if semantic in {"shaft", "tip"}:
                functional["radius_outer"] = min(other)
                functional["length"] = 2.0 * float(half[index])
            if semantic in {"loop", "aperture"}:
                functional["radius_inner"] = float(radius_inner)
            if insertion_depth > 0.0:
                functional["insertion_depth"] = float(insertion_depth)
            payload["functional"] = functional
        return {"feature": payload}

    def entity_state(self, name: str, tool: str = "sim.get_entity_state") -> dict[str, Any]:
        position, q = self.p.pose(name)
        center, half, box_q = self._box(tool, name)
        velocity = self.p.velocity(name)
        return {"name": name, "kind": self.kind(name), "movable": bool(self.p.movable(name)),
                "pose": {"position": vec3(position), "rotation": quat_xyzw(q)},
                "obb": self._obb(center, half, box_q),
                "velocity": None if velocity is None else {"linear": vec3(velocity[0]), "angular": vec3(velocity[1])},
                "parts": list(self.p.parts(name)), "features": list(self.p.features(name)),
                "articulations": list(self.p.articulations(name)), **self._frame(), "source": SOURCE,
                "backend_id": name}

    def get_entity_state(self, entity: str) -> dict[str, Any]:
        name = self.resolve("sim.get_entity_state", entity)
        return {"entity": self.entity_state(name), "frame_convention": self.p.frame_convention}

    def list_articulations(self, entity: str = "") -> dict[str, Any]:
        names = [self.resolve("sim.list_articulations", entity)] if entity else self.p.names()
        rows = [self._articulation_state(name, a) for name in names for a in self.p.articulations(name)]
        return {"entity": names[0] if entity else None, "articulations": rows, "source": SOURCE}

    def get_articulation(self, entity: str, articulation: str = "") -> dict[str, Any]:
        tool = "sim.get_articulation"
        name = self.resolve(tool, entity)
        return {"articulation": self._articulation_state(name, self._pick_articulation(tool, name, articulation))}

    def get_success(self) -> dict[str, Any]:
        return {"success": bool(self.p.success()), "frames": int(self.p.step()), "source": SOURCE}

    # ----------------------------------------------------------------- conditions
    def evaluate_condition(self, condition: Any) -> dict[str, Any]:
        satisfied, diagnostics = self._eval(condition)
        return {"satisfied": bool(satisfied), "condition": plain(condition), "diagnostics": plain(diagnostics),
                "step": int(self.p.step()), "frame": "world", "source": SOURCE}

    def _eval(self, condition: Any) -> tuple[bool, dict[str, Any]]:
        tool = "sim.evaluate_condition"
        if isinstance(condition, (list, tuple)):
            condition = {"all": list(condition)}
        if not isinstance(condition, Mapping) or len(condition) != 1:
            raise _tool_error(tool, f"a condition is a one-key mapping {{head: arguments}} with head in "
                                    f"{sorted(CONDITION_HEADS)}; got {condition!r}")
        (head, args), = condition.items()
        if head in ("all", "any"):
            if not isinstance(args, (list, tuple)) or not args:
                raise _tool_error(tool, f"{head!r} takes a non-empty list of conditions")
            parts = [self._eval(child) for child in args]
            ok = all(p[0] for p in parts) if head == "all" else any(p[0] for p in parts)
            return ok, {head: [{"satisfied": p[0], "diagnostics": p[1]} for p in parts]}
        if head == "not":
            ok, diag = self._eval(args)
            return (not ok), {"not": {"satisfied": ok, "diagnostics": diag}}
        if head in ("success", "task_success"):
            ok = bool(self.p.success())
            return ok, {"native_success": ok, "detail": self.p.success_detail()}
        fn = getattr(self, f"_c_{head}", None)
        if fn is None:
            extra = self.p.extra_condition(head, args)
            if extra is not None:
                return extra
            raise _tool_error(tool, f"unknown condition {head!r}; known: {sorted(CONDITION_HEADS)}")
        if not isinstance(args, Mapping):
            raise _tool_error(tool, f"{head!r} takes a mapping of arguments, got {args!r}")
        params = inspect.signature(fn).parameters
        unknown = sorted(k for k in args if k not in params)
        if unknown:
            raise _tool_error(tool, f"{head!r} does not take {unknown}; it takes {list(params)}")
        try:
            return fn(**args)
        except TypeError as exc:
            raise _tool_error(tool, f"{head!r}: {exc}") from None

    def _world_box(self, name: str) -> dict[str, Any]:
        center, half, q = self._box("sim.evaluate_condition", name)
        R = rotmat(q)
        corners = center + (_CORNERS * half) @ R.T
        return {"center": center, "half": half, "R": R, "bottom": float(corners[:, 2].min()),
                "top": float(corners[:, 2].max())}

    @staticmethod
    def _horizontal_axes(R: np.ndarray) -> list[int]:
        up = int(np.argmax(np.abs(R[2, :])))
        return [i for i in range(3) if i != up]

    def _who(self, tool: str, who: str) -> str:
        return "robot" if str(who).lower() in _ROBOT_WORDS else self.resolve(tool, who)

    def _c_holding(self, entity: str, arm: str = ""):
        tool = "sim.evaluate_condition"
        name = self.resolve(tool, entity)
        held = self.p.holding(name, arm)
        if held is None:
            raise _tool_error(tool, "this simulator reports no grasp state")
        if arm:
            arms = [a for a in held if a == arm or str(arm) in str(a)]
            if not arms:
                raise _tool_error(tool, f"no arm {arm!r}; arms are {sorted(held)}")
            held = {a: held[a] for a in arms}
        return any(held.values()), {"entity": name, "held_by": held}

    def _c_touching(self, a: str, b: str = ""):
        tool = "sim.evaluate_condition"
        na = self._who(tool, a)
        nb = self._who(tool, b) if b else None
        value = self.p.touching(na, nb)
        if value is None:
            raise _tool_error(tool, "this simulator reports no contacts")
        return bool(value), {"a": na, "b": nb or "anything", "contact": bool(value)}

    def _c_inside(self, entity: str, container: str, require_contact: bool = False, tolerance_m: float = 0.0):
        tool = "sim.evaluate_condition"
        n, c = self.resolve(tool, entity), self.resolve(tool, container)
        E, C = self._world_box(n), self._world_box(c)
        local = C["R"].T @ (E["center"] - C["center"])
        within = all(abs(float(local[i])) <= float(C["half"][i]) + float(tolerance_m)
                     for i in self._horizontal_axes(C["R"]))
        height = (E["bottom"] >= C["bottom"] - float(tolerance_m) - 1e-3) and \
            (float(E["center"][2]) <= C["top"] + float(tolerance_m))
        ok, contact = within and height, None
        if require_contact:
            contact = self.p.touching(n, c)
            if contact is None:
                raise _tool_error(tool, "require_contact: this simulator reports no contacts")
            ok = ok and bool(contact)
        return ok, {"entity": n, "container": c, "center_in_container_frame": vec3(local),
                    "container_half_extent": vec3(C["half"]), "footprint_inside": within,
                    "entity_bottom_z": E["bottom"], "container_bottom_z": C["bottom"],
                    "entity_center_z": float(E["center"][2]), "container_top_z": C["top"], "height_ok": height,
                    "contact": contact}

    def _c_on(self, entity: str, support: str, tolerance_m: float = 0.02, strict: bool = False):
        tool = "sim.evaluate_condition"
        n, s = self.resolve(tool, entity), self.resolve(tool, support)
        E, S = self._world_box(n), self._world_box(s)
        local = S["R"].T @ (E["center"] - S["center"])
        margin = 0.0 if strict else float(tolerance_m)
        footprint = all(abs(float(local[i])) <= float(S["half"][i]) + margin for i in self._horizontal_axes(S["R"]))
        gap = E["bottom"] - S["top"]
        height = (E["bottom"] >= S["bottom"] - 1e-3) and (gap <= float(tolerance_m)) and \
            (float(E["center"][2]) > float(S["center"][2]))
        ok, contact = footprint and height, None
        if strict:
            contact = self.p.touching(n, s)
            if contact is None:
                raise _tool_error(tool, "strict: this simulator reports no contacts")
            ok = ok and bool(contact)
        return ok, {"entity": n, "support": s, "center_in_support_frame": vec3(local),
                    "support_half_extent": vec3(S["half"]), "footprint_inside": footprint,
                    "entity_bottom_z": E["bottom"], "support_top_z": S["top"], "support_bottom_z": S["bottom"],
                    "gap_m": float(gap), "height_ok": height, "contact": contact, "strict": bool(strict)}

    def _c_near(self, entity: str, reference: Any = None, position: Any = None, distance_m: float = 0.02,
                axes: str = "xyz"):
        tool = "sim.evaluate_condition"
        if (reference is None) == (position is None):
            raise _tool_error(tool, "'near' takes exactly one of reference (an entity name) or position")
        n = self.resolve(tool, entity)
        p = self._world_box(n)["center"]
        ref = reference if reference is not None else position
        if isinstance(ref, Mapping) and {"x", "y", "z"} <= set(ref):
            rname, r = "point", np.array([ref["x"], ref["y"], ref["z"]], dtype=np.float64)
        elif isinstance(ref, (list, tuple)) and len(ref) == 3:
            rname, r = "point", np.asarray(ref, dtype=np.float64)
        else:
            rname = self.resolve(tool, ref)
            r = self._world_box(rname)["center"]
        idx = [{"x": 0, "y": 1, "z": 2}[a] for a in str(axes) if a in "xyz"] or [0, 1, 2]
        d = float(np.linalg.norm((p - r)[idx]))
        return d <= float(distance_m), {"entity": n, "reference": rname, "distance_m": d,
                                         "threshold_m": float(distance_m), "axes": "".join("xyz"[i] for i in idx),
                                         "entity_center": vec3(p), "reference_point": vec3(r)}

    def _c_settled(self, entity: str, linear_m_s: float = 0.02, angular_rad_s: float | None = None):
        tool = "sim.evaluate_condition"
        n = self.resolve(tool, entity)
        v = self.p.velocity(n)
        if v is None:
            raise _tool_error(tool, "this simulator reports no velocities")
        lin, ang = float(np.linalg.norm(v[0])), float(np.linalg.norm(v[1]))
        ok = lin <= float(linear_m_s) and (angular_rad_s is None or ang <= float(angular_rad_s))
        return ok, {"entity": n, "linear_m_s": lin, "angular_rad_s": ang}

    def _c_articulation(self, entity: str, articulation: str = "", progress: float | None = None,
                        position: float | None = None, comparison: str = "at_least", tolerance: float = 0.02):
        tool = "sim.evaluate_condition"
        if (progress is None) == (position is None):
            raise _tool_error(tool, "'articulation' takes exactly one of progress (0..1) or position (m or rad)")
        n = self.resolve(tool, entity)
        state = self._articulation_state(n, self._pick_articulation(tool, n, articulation))
        key, target = ("progress", progress) if progress is not None else ("position", position)
        value = state[key]
        if value is None:
            raise _tool_error(tool, f"articulation {state['name']!r} has no finite limits; compare its position")
        cmp = str(comparison)
        if cmp in ("at_least", ">=", "ge"):
            ok = value >= float(target) - 1e-9
        elif cmp in ("at_most", "<=", "le"):
            ok = value <= float(target) + 1e-9
        elif cmp in ("near", "equal", "=="):
            ok = abs(value - float(target)) <= float(tolerance)
        else:
            raise _tool_error(tool, "comparison must be at_least, at_most or near")
        return ok, {"entity": n, "articulation": state["name"], key: value, "target": float(target),
                    "comparison": cmp, "state": state}

    def _c_upright(self, entity: str, max_tilt_deg: float = 15.0):
        tool = "sim.evaluate_condition"
        n = self.resolve(tool, entity)
        i, sign = self.up_axis(n)
        up = rotmat(self._box(tool, n)[2])[:, i] * sign
        tilt = math.degrees(math.acos(float(np.clip(up[2], -1.0, 1.0))))
        return tilt <= float(max_tilt_deg), {"entity": n, "tilt_deg": tilt, "up_axis": "xyz"[i]}

    # ----------------------------------------------------------------- registration
    def functions(self) -> dict[str, Callable[..., Any]]:
        return {name: getattr(self, name.split(".", 1)[1]) for name in TOOLS}


def _unregister(registry: Any, name: str) -> None:
    registry._tools.pop(name, None)
    registry.python_adapter._callables.pop(name, None)
    registry.python_adapter._requires_ctx.pop(name, None)
    rpc = getattr(registry, "rpc_adapter", None)
    if rpc is not None:
        rpc._clients.pop(name, None)


def register(registry: Any, tools: PrivilegedTools, *, wrap: Callable[[Callable], Callable] | None = None,
             replace: bool = True, keep: Sequence[str] = ()) -> list[str]:
    """Register the spec tools on a GaP `ToolRegistry` (`connector.tool_registry`). `wrap` wraps each function
    (e.g. a lock for a simulator that is not thread safe); `replace` re-registers a name the connector already
    has, except the names in `keep`. Returns the names registered."""
    done = []
    for name, fn in tools.functions().items():
        if name in registry._tools:
            if not replace or name in keep:
                continue
            _unregister(registry, name)
        call = wrap(fn) if wrap is not None else fn
        if call is not fn:
            try:
                call.__signature__ = inspect.signature(fn)  # type: ignore[attr-defined]
                call.__doc__ = fn.__doc__
            except (AttributeError, TypeError, ValueError):
                pass
        registry.register_callable(name, call, summary=TOOLS[name]["summary"], tags=("privileged",))
        done.append(name)
    return done
