"""Reusable privileged-state extraction for robosuite / MuJoCo environments."""

from __future__ import annotations

from types import MappingProxyType
from collections.abc import Iterator
from typing import Any, Mapping

import numpy as np


def rigid(position: Any, rotation: Any) -> np.ndarray:
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = np.asarray(rotation, dtype=np.float64)
    pose[:3, 3] = np.asarray(position, dtype=np.float64)
    return pose


def quat_xyzw_to_matrix(quaternion: Any) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    return Rotation.from_quat(np.asarray(quaternion, dtype=np.float64)).as_matrix()


def freeze(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        frozen = value.copy()
        frozen.setflags(write=False)
        return frozen
    if isinstance(value, Mapping):
        return MappingProxyType({str(key): freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(freeze(item) for item in value)
    return value


def _names(model: Any, kind: str) -> tuple[str, ...]:
    names = getattr(model, f"{kind}_names", ())
    return tuple(name.decode() if isinstance(name, bytes) else str(name) for name in names if name)


class _NamedState(Mapping[str, Any]):
    """Read-only, lazy view: every simulator name is available without copying all each step."""

    def __init__(self, env: Any, kind: str):
        self.env = env
        self.kind = kind
        self.names = _names(env.sim.model, kind)

    def __iter__(self) -> Iterator[str]:
        return iter(self.names)

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, name: str) -> Any:
        if name not in self.names:
            raise KeyError(name)
        model, data = self.env.sim.model, self.env.sim.data
        index = getattr(model, f"{self.kind}_name2id")(name)
        if self.kind in {"body", "geom"}:
            positions = getattr(data, f"{self.kind}_xpos")
            rotations = getattr(data, f"{self.kind}_xmat")
            value = rigid(positions[index], rotations[index].reshape(3, 3))
        elif self.kind == "site":
            value = np.asarray(data.site_xpos[index], dtype=np.float64).copy()
        elif self.kind == "joint":
            addresses = model.jnt_qposadr
            start = int(addresses[index])
            end = int(addresses[index + 1]) if index + 1 < model.njnt else int(model.nq)
            raw = np.asarray(data.qpos[start:end], dtype=np.float64)
            value = float(raw[0]) if raw.size == 1 else raw.copy()
        elif self.kind == "joint_limit":
            value = np.asarray(model.jnt_range[index], dtype=np.float64).copy()
        else:
            raise KeyError(name)
        if isinstance(value, np.ndarray):
            value.setflags(write=False)
        return value


class _JointLimits(_NamedState):
    def __init__(self, env: Any):
        super().__init__(env, "joint_limit")
        model = env.sim.model
        self.names = tuple(
            name for name in _names(model, "joint")
            if bool(model.jnt_limited[model.joint_name2id(name)])
        )

    def __getitem__(self, name: str) -> Any:
        if name not in self.names:
            raise KeyError(name)
        model = self.env.sim.model
        value = np.asarray(model.jnt_range[model.joint_name2id(name)], dtype=np.float64).copy()
        value.setflags(write=False)
        return value


def _contacts(env: Any) -> tuple[tuple[str, str], ...]:
    model, data = env.sim.model, env.sim.data
    pairs = []
    for index in range(data.ncon):
        contact = data.contact[index]
        first = model.geom_id2name(contact.geom1) or f"geom_{contact.geom1}"
        second = model.geom_id2name(contact.geom2) or f"geom_{contact.geom2}"
        pairs.append((first, second))
    return tuple(pairs)


def privileged_state(
    env: Any,
    observation: Mapping[str, Any],
    timestep: int,
    task_flags: Mapping[str, Any],
) -> Mapping[str, Any]:
    """Expose every named body, geom, site and joint, not a hand-picked subset."""
    state = {
        "observations": freeze(dict(observation)),
        "eef_pose": freeze(rigid(
            observation["robot0_eef_pos"],
            quat_xyzw_to_matrix(observation["robot0_eef_quat"]),
        )),
        "bodies": _NamedState(env, "body"),
        "geoms": _NamedState(env, "geom"),
        "sites": _NamedState(env, "site"),
        "joints": _NamedState(env, "joint"),
        "joint_limits": _JointLimits(env),
        "contacts": _contacts(env),
        "task_flags": freeze(dict(task_flags)),
        "timestep": int(timestep),
    }
    # Lazy named views are themselves immutable and return copied read-only arrays.
    return MappingProxyType(state)


_GEOM_TYPES = {
    0: "plane", 1: "hfield", 2: "sphere", 3: "capsule",
    4: "ellipsoid", 5: "cylinder", 6: "box", 7: "mesh",
}


def _geom_half_extent(model: Any, index: int) -> np.ndarray:
    """Half-extents of one geom in its own frame, whatever its primitive type."""
    kind = int(model.geom_type[index])
    size = np.asarray(model.geom_size[index], dtype=np.float64)
    if kind == 6 or kind == 4:  # box, ellipsoid
        return size[:3].copy()
    if kind == 2:  # sphere
        return np.repeat(size[0], 3)
    if kind == 3:  # capsule: size = (radius, half length of the cylindrical part)
        return np.array([size[0], size[0], size[1] + size[0]])
    if kind == 5:  # cylinder
        return np.array([size[0], size[0], size[1]])
    if kind == 7:  # mesh: measure the actual vertices, geom_size is not meaningful
        data_id = int(model.geom_dataid[index])
        start = int(model.mesh_vertadr[data_id])
        count = int(model.mesh_vertnum[data_id])
        verts = np.asarray(model.mesh_vert[start:start + count], dtype=np.float64)
        return np.maximum(np.abs(verts.max(axis=0)), np.abs(verts.min(axis=0)))
    return np.repeat(float(model.geom_rbound[index]), 3)


def _link_prefixes(env: Any) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Name prefixes of the arm and its mount, and of the parts worth reporting.

    The robot's own link meshes are model data no policy ever reasons about, while
    the gripper's are how it decides where to close. Both are derived from the live
    robot objects so this holds for any robot, mount and gripper combination.
    """
    skip: list[str] = []
    keep: list[str] = []
    for index, robot in enumerate(getattr(env, "robots", []) or []):
        for holder, default, bucket in (
            (getattr(robot, "robot_model", None), f"robot{index}_", skip),
            (getattr(robot, "mount", None) or getattr(robot, "base", None), f"mount{index}_", skip),
            (getattr(robot, "gripper", None), f"gripper{index}_", keep),
        ):
            bucket.append(str(getattr(holder, "naming_prefix", None) or default))
    return tuple(skip), tuple(keep)


def contract_vocabulary(env: Any) -> dict[str, Any]:
    """The arm and its mount are off limits to a contract; the gripper is not.

    `_link_prefixes` already separates the two from the live robot objects, so this
    holds for any robot, mount and gripper combination without naming one.
    """
    skip, _ = _link_prefixes(env)
    return {"excluded_prefixes": sorted(skip)}


def kinematic_digest(env: Any, *, collision_only: bool = True, arm_links: bool = False) -> dict[str, Any]:
    """Static shape of every body: its geoms with sizes and poses in the body frame.

    This is fixed model data. An agent that is not handed it spends its first
    hour writing throwaway scripts to rediscover exactly these numbers, because
    the state mapping gives world poses but never sizes.

    The arm's own links are omitted by default. They are a third of the model and
    a policy never consults them; a briefing that lists them buries the handful of
    sizes -- the object, the container, the fingers -- that decide the task.
    """
    model = env.sim.model
    skip_prefixes, keep_prefixes = _link_prefixes(env)
    omitted: set[str] = set()
    bodies: dict[str, Any] = {}
    for index in range(int(model.ngeom)):
        collision = bool(model.geom_contype[index]) or bool(model.geom_conaffinity[index])
        if collision_only and not collision:
            continue
        body_id = int(model.geom_bodyid[index])
        body = model.body_id2name(body_id) or f"body_{body_id}"
        if not arm_links and body.startswith(skip_prefixes) and not body.startswith(keep_prefixes):
            omitted.add(body)
            continue
        half = _geom_half_extent(model, index)
        position = np.asarray(model.geom_pos[index], dtype=np.float64)
        rotation = quat_wxyz_to_matrix(model.geom_quat[index])
        entry = bodies.setdefault(body, {"geoms": [], "local_aabb": None})
        entry["geoms"].append({
            "name": model.geom_id2name(index) or f"geom_{index}",
            "type": _GEOM_TYPES.get(int(model.geom_type[index]), "unknown"),
            "half_extent": half.tolist(),
            "pos": position.tolist(),
            "quat_wxyz": np.asarray(model.geom_quat[index], dtype=np.float64).tolist(),
            "collision": collision,
        })
        # Axis-aligned bound of the rotated box, accumulated over the body.
        spread = np.abs(rotation) @ half
        low, high = position - spread, position + spread
        current = entry["local_aabb"]
        entry["local_aabb"] = [low.tolist(), high.tolist()] if current is None else [
            np.minimum(current[0], low).tolist(), np.maximum(current[1], high).tolist()
        ]
    parents = {
        model.body_id2name(index) or f"body_{index}":
            model.body_id2name(int(model.body_parentid[index])) or "world"
        for index in range(int(model.nbody))
    }
    for name, entry in bodies.items():
        entry["parent"] = parents.get(name, "world")
    return {
        "frame": "each geom pos/quat is expressed in its own body frame",
        "half_extent": "half sizes along the geom's local x, y, z",
        "local_aabb": "[min, max] corner of the body's collision geoms, in the body frame",
        "collision_only": collision_only,
        "omitted_arm_links": sorted(omitted),
        "omitted_note": (
            f"{len(omitted)} arm and mount links are omitted; their world poses are still in "
            "the state mapping, only their collision meshes are left out."
        ) if omitted else "",
        "bodies": dict(sorted(bodies.items())),
    }


def quat_wxyz_to_matrix(quaternion: Any) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    value = np.asarray(quaternion, dtype=np.float64)
    return Rotation.from_quat(np.roll(value, -1)).as_matrix()


def control_digest(env: Any) -> dict[str, Any]:
    """Derive the action-to-motion law from the live controller, not from prose.

    Every number here is read off the controller object, so this stays correct
    for any robosuite controller a future task selects.
    """
    controller = env.robots[0].controller
    input_max = np.asarray(getattr(controller, "input_max", []), dtype=np.float64)
    output_max = np.asarray(getattr(controller, "output_max", []), dtype=np.float64)
    delta = bool(getattr(controller, "use_delta", getattr(controller, "control_delta", False)))
    control_freq = float(getattr(controller, "control_freq", env.control_freq))
    digest: dict[str, Any] = {
        "controller": type(controller).__name__,
        "control_delta": delta,
        "control_freq_hz": control_freq,
        "seconds_per_action": 1.0 / control_freq if control_freq else None,
        "sim_steps_per_action": int(round(1.0 / (control_freq * float(
            getattr(controller, "model_timestep", env.model_timestep))))) if control_freq else None,
        "input_range": [(-input_max).tolist(), input_max.tolist()],
        "output_range_per_action": [(-output_max).tolist(), output_max.tolist()],
        "kp": np.atleast_1d(np.asarray(getattr(controller, "kp", []), dtype=np.float64)).tolist(),
        "kd": np.atleast_1d(np.asarray(getattr(controller, "kd", []), dtype=np.float64)).tolist(),
    }
    if delta and output_max.size >= 3:
        digest["law"] = (
            "goal = measured_now + action * output_range_per_action; a full-scale action "
            f"asks for {output_max[0]:.3f} m of translation per control step, and the goal is "
            "re-anchored to the measured pose every step, so a saturated command does not "
            "accumulate. Steady-state pushing force is bounded by kp * clamped error."
        )
        if digest["kp"]:
            digest["max_steady_push_newtons"] = float(np.asarray(digest["kp"])[0] * output_max[0])
    return digest


def robot_joint_limits(env: Any) -> dict[str, Any]:
    """Per-robot arm joint ranges, keyed by the observation channel that reports them."""
    model = env.sim.model
    limits: dict[str, Any] = {}
    for index, robot in enumerate(env.robots):
        joints = list(getattr(robot, "robot_joints", []) or [])
        if not joints:
            continue
        # Observation channels are named <prefix>joint_pos; recover the prefix from the
        # joint names so this does not depend on a robosuite version's attribute layout.
        prefix = getattr(getattr(robot, "robot_model", None), "naming_prefix", None)
        if not prefix:
            head = joints[0]
            prefix = head[:head.rindex("joint")] if "joint" in head else f"robot{index}_"
        ranges = [np.asarray(model.jnt_range[model.joint_name2id(name)], dtype=np.float64).tolist()
                  for name in joints]
        limits[f"{prefix}joint_pos"] = {"joints": joints, "range": ranges}
    return limits


def _robot_prefix(robot: Any, index: int) -> str:
    return str(getattr(getattr(robot, "robot_model", None), "naming_prefix", None)
               or f"robot{index}_")


def anchor_frames(env: Any) -> dict[str, Any]:
    """Every arm's base, taken from the live robot rather than matched by name.

    `robot_model.root_body` is the arm's own root. Guessing instead -- anything
    ending in `_base` -- would also pick up scene furniture: Kitchen has a
    `Stove1_base` and a `mount0_base` sitting right next to `robot0_base`.

    Cylindrical, because these are fixed-base serial arms: reach falls off with
    horizontal distance from the column, and height and azimuth do not constrain it
    the same way. A different embodiment would say something different here, which is
    exactly why the choice belongs to the adapter and not to the briefing code.
    """
    frames: dict[str, Any] = {}
    for index, robot in enumerate(getattr(env, "robots", []) or []):
        root = getattr(getattr(robot, "robot_model", None), "root_body", None)
        if not root:
            continue
        frames[f"{_robot_prefix(robot, index)}base"] = {
            "body": str(root),
            "coordinates": "cylindrical",
            "note": ("radius is the horizontal distance from the arm's own column. It is "
                     "the coordinate a fixed-base arm's reach is limited in; world x and y "
                     "are not."),
        }
    return frames


def embodiment_digest(env: Any) -> dict[str, Any]:
    """The arm itself: where it stands, how far each joint turns, how it likes to sit.

    Everything is read off the live robot and its controller with `getattr`, so a
    controller that has no null-space posture simply reports one key fewer rather
    than breaking, and a different arm reports its own joint count.
    """
    model = env.sim.model
    robots: dict[str, Any] = {}
    for index, robot in enumerate(getattr(env, "robots", []) or []):
        prefix = _robot_prefix(robot, index)
        joints = list(getattr(robot, "robot_joints", []) or [])
        entry: dict[str, Any] = {
            "model": type(getattr(robot, "robot_model", robot)).__name__,
            "base_body": str(getattr(getattr(robot, "robot_model", None), "root_body", "") or ""),
            "joints": [
                {"name": name,
                 "range_rad": np.asarray(
                     model.jnt_range[model.joint_name2id(name)], dtype=np.float64).tolist()}
                for name in joints
            ],
        }
        base = entry["base_body"]
        if base:
            entry["base_pos"] = np.asarray(
                model.body_pos[model.body_name2id(base)], dtype=np.float64).tolist()
        for label, holder, attribute in (
            ("rest_qpos", robot, "init_qpos"),
            ("nullspace_qpos", getattr(robot, "controller", None), "initial_joint"),
        ):
            value = getattr(holder, attribute, None)
            if value is not None:
                entry[label] = np.asarray(value, dtype=np.float64).round(4).tolist()
        robots[prefix.rstrip("_")] = entry
    return {
        "note": ("Joint ranges are the hard stops. `rest_qpos` is the posture every episode "
                 "starts from and `nullspace_qpos` is the posture the controller drifts back "
                 "toward when the task leaves it a choice; neither is a target, both are "
                 "where this arm has the most room."),
        "robots": robots,
    }


def state_schema(env: Any | None = None) -> dict[str, Any]:
    result: dict[str, Any] = {
        "read_only": True,
        "pose_format": "4x4 world-frame homogeneous matrix",
        "keys": {
            "observations": "all environment observations by name",
            "eef_pose": "robot end-effector pose",
            "bodies": "every named MuJoCo body -> world pose",
            "geoms": "every named MuJoCo geom -> world pose",
            "sites": "every named MuJoCo site -> world xyz",
            "joints": "every named MuJoCo joint -> qpos scalar/vector",
            "joint_limits": "every limited named joint -> [low, high]",
            "contacts": "active pairs of geom names",
            "task_flags": "adapter-defined task predicates",
            "timestep": "zero-based control step",
        },
    }
    if env is not None:
        result["available_names"] = {
            plural: list(_names(env.sim.model, kind))
            for kind, plural in (("body", "bodies"), ("geom", "geoms"), ("site", "sites"), ("joint", "joints"))
        }
        result["observation_keys"] = sorted(env._get_observations(force_update=True))
    return result
