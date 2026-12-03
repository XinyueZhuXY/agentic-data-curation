"""Bounded contact sweep from an engagement pose until a portable stop condition holds.

Adapted from actuating-controls' canonical ``actuate_until``. This platform has
no ``sim.evaluate_condition`` and no Cartesian move, so:

- each sweep increment is a planned ``robot.go_to_pose`` of ``step_m`` along
  ``sweep_direction`` from the last commanded pose (orientation held);
- the stop condition is read from the robot's own state, not from the
  simulator: ``{"kind": "contact_stall", "lag_m": L}`` holds once the gripper
  centre lags its commanded position along the sweep by more than ``L`` (the
  hand is resting on the control and pushing it), and
  ``{"kind": "depth", "tcp_z": Z}`` holds once the gripper centre is at or
  below ``Z``.

The engagement pose is the first plannable one of: the declared pose, then the
same point with the hand yawed about the sweep axis by each of ``yaw_deg``,
then lower by each of ``lower_m`` (a far bell is easier to reach low).
"""

import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

logger = logging.getLogger(__name__)

TCP_OFFSET_M = 0.12


class Output(TypedDict):
    route: str
    verification: dict
    iterations: int
    final_pose: dict
    engagement: dict


def _p(pose: dict) -> np.ndarray:
    pos = pose["position"] if "position" in pose else pose
    return np.array([pos["x"], pos["y"], pos["z"]], dtype=float)


def _pose(res: Any) -> dict:
    if isinstance(res, dict) and "pose" in res:
        return res["pose"]
    return res


def _tcp(ctx: NodeContext, arm_id: int) -> np.ndarray:
    return _p(_pose(ctx.tool("robot.get_tcp_pose", arm_id=arm_id)))


def _check(cond: dict, cmd_tcp: np.ndarray, tcp: np.ndarray, direction: np.ndarray) -> dict:
    lag = float((cmd_tcp - tcp) @ direction)
    if cond.get("kind") == "depth":
        ok = bool(tcp[2] <= float(cond["tcp_z"]))
    else:
        ok = lag > float(cond.get("lag_m", 0.004))
    return {"satisfied": ok, "lag_m": lag, "tcp": [float(v) for v in tcp],
            "commanded_tcp": [float(v) for v in cmd_tcp]}


def _variants(pose: dict, direction: np.ndarray, yaws: list, lowers: list) -> list:
    rot = pose["rotation"]
    base = Rotation.from_quat([rot["x"], rot["y"], rot["z"], rot["w"]])
    out = []
    for low in [0.0] + [float(v) for v in lowers]:
        for yaw in [0.0] + [float(v) for v in yaws]:
            r = Rotation.from_rotvec(np.radians(yaw) * -direction) * base
            x, y, z, w = r.as_quat()
            p = _p(pose) + low * direction
            out.append(({"position": {"x": float(p[0]), "y": float(p[1]), "z": float(p[2])},
                         "rotation": {"w": float(w), "x": float(x), "y": float(y), "z": float(z)}},
                        {"yaw_deg": yaw, "lower_m": low}))
    return out


def run(
    ctx: NodeContext,
    engagement_pose: dict,
    sweep_direction: dict,
    success_condition: dict,
    arm_id: int,
    grip_fraction: float = 0.0,
    step_m: float = 0.01,
    max_distance_m: float = 0.10,
    yaw_deg: list = (30.0, -30.0, 60.0, -60.0, 90.0),
    lower_m: list = (0.03,),
) -> Output:
    direction = np.array([sweep_direction["x"], sweep_direction["y"], sweep_direction["z"]], dtype=float)
    norm = float(np.linalg.norm(direction))
    if norm <= 1e-12:
        raise ValueError("sweep_direction must be non-zero")
    direction /= norm
    arm_id = int(arm_id)
    ctx.tool("robot.set_grip", arm_id=arm_id, fraction=float(grip_fraction))

    engaged, tried = None, []
    for pose, how in _variants(engagement_pose, direction, list(yaw_deg), list(lower_m)):
        try:
            ctx.tool("robot.go_to_pose", arm_id=arm_id, pose=pose)
        except Exception as exc:  # noqa: BLE001 - a failed plan moves nothing; try the next variant
            tried.append({**how, "error": str(exc)[:160]})
            continue
        engaged = (pose, how)
        break
    if engaged is None:
        raise RuntimeError(f"no engagement pose was plannable for arm {arm_id} above "
                           f"{[round(v, 3) for v in _p(engagement_pose)]}: {tried}")
    latest, how = engaged
    logger.info("engaged", extra={"data": {**how, "failed_variants": tried}})

    cmd = _p(latest)
    rot = dict(latest["rotation"])
    steps = max(1, int(np.ceil(float(max_distance_m) / float(step_m))))
    verification: dict = {"satisfied": False}
    for iteration in range(1, steps + 1):
        nxt = cmd + float(step_m) * direction
        target = {"position": {"x": float(nxt[0]), "y": float(nxt[1]), "z": float(nxt[2])}, "rotation": rot}
        try:
            ctx.tool("robot.go_to_pose", arm_id=arm_id, pose=target)
        except Exception as exc:  # noqa: BLE001
            logger.warning("sweep step not plannable", extra={"data": {"iteration": iteration, "error": str(exc)[:200]}})
            break
        cmd, latest = nxt, target
        tcp = _tcp(ctx, arm_id)
        cmd_tcp = cmd + TCP_OFFSET_M * direction
        verification = _check(success_condition, cmd_tcp, tcp, direction)
        logger.info("sweep", extra={"data": {"iteration": iteration, **verification}})
        if verification["satisfied"]:
            return {"route": "activated", "verification": verification, "iterations": iteration,
                    "final_pose": latest, "engagement": how}
    return {"route": "not_activated", "verification": verification, "iterations": steps,
            "final_pose": latest, "engagement": how}
