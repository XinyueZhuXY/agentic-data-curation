"""The shared privileged tools (sim_adapters/privileged_spec.py) for robosuite-family episodes (robomimic, MimicGen,
LIBERO).

The scene is GaP's MuJoCo scene adapter (the one GaP's robosuite connector already builds; connector world = the robot
base frame): its entities, parts, features and articulations; an entity's box covers the collision geometry of every
body it owns at the bodies' live poses. Grasps are read from robosuite's own finger-pad
geom groups (both pads touching the object), velocities and contacts from the MuJoCo data. `install` replaces the
spec tools on the connector with the shared implementation; GaP's other read-only tools stay, and condition heads
beyond the spec (`flag`, `joint`, `offset`, `in_box`, `ref`) are answered by GaP's own evaluator.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from sim_adapters.privileged import PrivilegedTools, SceneProvider, box_of_points, register


def _geom_ids_of(model: Any, names: Any) -> set[int]:
    out = set()
    for name in names or ():
        try:
            out.add(int(model.geom_name2id(name)))
        except Exception:  # noqa: BLE001 - robosuite 1.5 / mujoco bindings
            try:
                import mujoco
                gid = mujoco.mj_name2id(model._model if hasattr(model, "_model") else model,
                                        mujoco.mjtObj.mjOBJ_GEOM, name)
                if gid >= 0:
                    out.add(int(gid))
            except Exception:  # noqa: BLE001
                pass
    return out


def _grippers(raw_env: Any) -> dict[str, Any]:
    """arm name -> robosuite gripper model (robosuite 1.4: one per robot; 1.5: one per arm)."""
    out: dict[str, Any] = {}
    for index, robot in enumerate(getattr(raw_env, "robots", []) or []):
        gripper = getattr(robot, "gripper", None)
        if isinstance(gripper, dict):
            for arm, model in gripper.items():
                out[f"robot{index}_{arm}"] = model
        elif gripper is not None:
            out[f"robot{index}"] = gripper
    return out


class RobosuiteScene(SceneProvider):
    def __init__(self, connector: Any, raw_env: Any, success: Callable[[], bool], step: Callable[[], int]) -> None:
        self.connector = connector
        self.raw_env = raw_env
        self._success = success
        self._step = step

    # ------------------------------------------------------------------ GaP's scene adapter
    @property
    def adapter(self) -> Any:
        ensure = getattr(self.connector, "_ensure_world_adapter", None)
        return ensure() if callable(ensure) else self.connector._world_adapter

    @property
    def frame_convention(self) -> str:  # type: ignore[override]
        naming = getattr(self.adapter, "reference_frame_name", None)
        return str(naming()) if callable(naming) else "robot_base"

    def _sim(self) -> Any:
        return getattr(self.adapter, "_sim", None) or self.raw_env.sim

    def names(self) -> list[str]:
        return list(self.adapter.object_names())

    def movable(self, name: str) -> bool:
        return name in set(self.adapter.movable_object_names())

    def pose(self, name: str):
        pose = self.adapter.object_pose(name)
        if pose is None:
            raise KeyError(name)
        return np.asarray(pose[0], dtype=np.float64), np.asarray(pose[1], dtype=np.float64)

    def box(self, name: str):
        """The box, in the entity's orientation, of the collision geometry of every body it owns, each at its live
        pose (an articulated part such as an opened lid included)."""
        adapter = self.adapter
        members = [b for b, owner in adapter._body_owner.items() if owner == name and b in adapter._body_aabbs]
        if not members:
            return adapter.object_box(name)
        data = self._sim().data
        base_t, base_Rt = adapter._reference_transform()
        corners = np.array([[sx, sy, sz] for sx in (0, 1) for sy in (0, 1) for sz in (0, 1)], dtype=np.float64)
        points = []
        for b in members:
            lo, hi = adapter._body_aabbs[b]
            local = lo + corners * (hi - lo)
            R = np.asarray(data.body_xmat[b], dtype=np.float64).reshape(3, 3)
            world = local @ R.T + np.asarray(data.body_xpos[b], dtype=np.float64)
            points.append((world - base_t) @ base_Rt.T)
        return box_of_points(np.concatenate(points), self.pose(name)[1])

    def parts(self, name: str) -> list[str]:
        return list(self.adapter.part_names(name))

    def part_box(self, name: str, part: str):
        return self.adapter.object_box(part)

    def features(self, name: str) -> list[str]:
        fn = getattr(self.adapter, "feature_names", None)
        return list(fn(name)) if callable(fn) else self.parts(name)

    def feature_box(self, name: str, feature: str):
        fn = getattr(self.adapter, "feature_box", None)
        return fn(name, feature) if callable(fn) else self.part_box(name, feature)

    def articulations(self, name: str) -> list[str]:
        fn = getattr(self.adapter, "articulation_names", None)
        return list(fn(name)) if callable(fn) else []

    def articulation(self, name: str, articulation: str) -> dict[str, Any]:
        state = self.adapter.articulation_state(articulation)
        if state is None:
            raise KeyError(articulation)
        out = dict(state)
        out["velocity"] = None
        try:   # the joint's velocity, from its DOF
            model, data = self._sim().model, self._sim().data
            jid = self.adapter._articulations[articulation][1]
            out["velocity"] = float(np.asarray(data.qvel)[int(np.asarray(model.jnt_dofadr)[jid])])
        except Exception:  # noqa: BLE001 - diagnostics only
            pass
        return out

    # ------------------------------------------------------------------ dynamics and contacts
    def _world(self) -> Any:
        return self.adapter.snapshot()

    def velocity(self, name: str):
        body = self._world().body(name)
        return np.asarray(body.linear_velocity, dtype=np.float64), np.asarray(body.angular_velocity, dtype=np.float64)

    def touching(self, a: str, b: str | None) -> bool:
        world = self._world()
        prefixes = tuple(getattr(self.adapter, "robot_link_prefixes", ()) or ())

        def is_robot(n: str) -> bool:
            return bool(prefixes) and str(n).startswith(prefixes)

        if a == "robot":
            if b is None:
                raise ValueError("touching: name an entity for the robot to touch")
            a, b = b, "robot"
        contacts = set(world.body(a).contacts)
        if b is None:
            return bool(contacts)
        if b == "robot":
            return any(is_robot(c) for c in contacts)
        return b in contacts

    def _object_geoms(self, name: str) -> set[int]:
        """The geoms of every body the entity owns (GaP's scene adapter: a body belongs to the nearest entity root
        above it, so a separately listed part such as a lid is its own entity)."""
        model = self._sim().model
        bodies = {b for b, owner in self.adapter._body_owner.items() if owner == name}
        body_of = np.asarray(model.geom_bodyid)
        return {g for g in range(int(model.ngeom)) if int(body_of[g]) in bodies}

    def arms(self) -> list[str]:
        return list(_grippers(self.raw_env))

    def holding(self, name: str, arm: str = "") -> dict[str, bool]:
        sim = self._sim()
        model, data = sim.model, sim.data
        target = self._object_geoms(name)
        pairs = {(int(data.contact[i].geom1), int(data.contact[i].geom2)) for i in range(int(data.ncon))}
        touching = {g for pair in pairs for g in pair if (pair[0] in target) != (pair[1] in target)}
        out = {}
        for arm_name, gripper in _grippers(self.raw_env).items():
            groups = getattr(gripper, "important_geoms", {}) or {}
            pads = [_geom_ids_of(model, groups.get(k)) for k in ("left_fingerpad", "right_fingerpad")]
            out[arm_name] = bool(target) and all(p and (p & touching) for p in pads)
        return out

    # ------------------------------------------------------------------ the task
    def success(self) -> bool:
        return bool(self._success())

    def step(self) -> int:
        return int(self._step())


def install(connector: Any, raw_env: Any, success: Callable[[], bool], step: Callable[[], int]) -> PrivilegedTools:
    """Replace the spec tools on a GaP robosuite connector with the shared implementation. Call after
    `connector.reset()` (the start pose of every entity is taken then)."""
    registry = connector.tool_registry
    gap_evaluate = registry.python_adapter._callables.get("sim.evaluate_condition")
    scene = RobosuiteScene(connector, raw_env, success, step)
    if gap_evaluate is not None:   # condition heads beyond the spec: GaP's own evaluator
        def extra(head: str, args: Any):
            if head not in ("flag", "joint", "offset", "in_box", "ref"):
                return None
            result = gap_evaluate(condition={head: args})
            return bool(result["satisfied"]), dict(result.get("diagnostics") or {})
        scene.extra_condition = extra  # type: ignore[method-assign]
    tools = PrivilegedTools(scene)
    register(registry, tools)
    tools.remember_start()
    connector._privileged_tools = tools
    return tools
