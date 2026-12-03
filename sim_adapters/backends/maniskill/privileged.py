"""The shared privileged tools (sim_adapters/privileged_spec.py) for ManiSkill3 episodes (SAPIEN, CPU simulation).

Entities are the task's actors (LiftPegUpright: `peg`; PegInsertionSide: `peg`, `box`) and the table
(`table`); the frame is the connector world, the robot base frame (ManiSkill world shifted by the robot base pose).
A box is the axis-aligned box, in the actor's own frame, of its PhysX collision shapes; a grasp is ManiSkill's own
`agent.is_grasping`; contacts are the last physics step's PhysX contacts. Read-only.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from sim_adapters.backends.sapien_geometry import body_components, contact_entities, world_points
from sim_adapters.privileged import PrivilegedTools, SceneProvider, box_of_points, mat_to_wxyz, register, rotmat

FRAME = "robot_base (ManiSkill world shifted by the robot base pose; z up, table top at z = 0)"


def _np(value: Any) -> np.ndarray:
    try:
        value = value.cpu().numpy()
    except AttributeError:
        pass
    return np.asarray(value, dtype=np.float64)


class ManiSkillScene(SceneProvider):
    frame_convention = FRAME

    def __init__(self, gap_env: Any, spec: dict[str, Any], success: Any) -> None:
        self.gap_env = gap_env
        self.u = gap_env.u
        self.spec = spec
        self._success = success
        self.actors = {name: getattr(self.u, name) for name in spec["objects"]}
        table = getattr(getattr(self.u, "table_scene", None), "table", None)
        if table is not None:
            self.actors["table"] = table

    def _base(self) -> np.ndarray:
        return np.linalg.inv(self.gap_env._world_from_base)

    def _T(self, actor: Any) -> np.ndarray:
        p = _np(actor.pose.raw_pose).reshape(-1, 7)[0]
        T = np.eye(4)
        T[:3, :3] = rotmat(p[3:7])
        T[:3, 3] = p[:3]
        return T

    def names(self) -> list[str]:
        return list(self.actors)

    def movable(self, name: str) -> bool:
        return name in self.spec["movable"]

    def pose(self, name: str):
        T = self._base() @ self._T(self.actors[name])
        return T[:3, 3].copy(), mat_to_wxyz(T[:3, :3])

    def box(self, name: str):
        actor = self.actors[name]
        T_world = self._T(actor)
        entity = actor._objs[0]
        pts = world_points((c, T_world) for c in body_components(entity))
        if pts is None:
            return None
        B = self._base()
        pts = pts @ B[:3, :3].T + B[:3, 3]
        return box_of_points(pts, self.pose(name)[1])

    def velocity(self, name: str):
        actor = self.actors[name]
        R = self._base()[:3, :3]
        try:
            return R @ _np(actor.linear_velocity).reshape(-1, 3)[0], R @ _np(actor.angular_velocity).reshape(-1, 3)[0]
        except Exception:  # noqa: BLE001 - a kinematic actor (the table) does not move
            return np.zeros(3), np.zeros(3)

    def _entities(self, who: str) -> set[Any]:
        if who == "robot":
            return {link._objs[0] for link in self.u.agent.robot.links}
        return {self.actors[who]._objs[0]}

    def touching(self, a: str, b: str | None) -> bool:
        ea = self._entities(a)
        eb = self._entities(b) if b else None
        for x, y in contact_entities(self.u.scene.px):
            for p, q in ((x, y), (y, x)):
                if p in ea and q not in ea and (eb is None or q in eb):
                    return True
        return False

    def arms(self) -> list[str]:
        return ["panda"]

    def holding(self, name: str, arm: str = "") -> dict[str, bool]:
        return {"panda": bool(_np(self.u.agent.is_grasping(self.actors[name])).reshape(-1)[0])}

    def success(self) -> bool:
        return bool(self._success(self.u))

    def step(self) -> int:
        return int(self.gap_env._sim_step_count)


def install(connector: Any, gap_env: Any, spec: dict[str, Any], success: Any) -> PrivilegedTools:
    """Replace the spec tools on the ManiSkill connector with the shared implementation (after the reset)."""
    tools = PrivilegedTools(ManiSkillScene(gap_env, spec, success))
    register(connector.tool_registry, tools)
    tools.remember_start()
    connector._privileged_tools = tools
    return tools
