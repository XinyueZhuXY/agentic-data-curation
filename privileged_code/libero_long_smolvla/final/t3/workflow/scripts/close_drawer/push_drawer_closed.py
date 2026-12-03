"""Push an open drawer shut with the closed fingertips, the hand tilted back from the push.

A drawer closes flush with the cabinet face and has to travel slightly past
it; a hand pushing upright reaches the face with its own body before the
fingertips do. Pitching the approach axis ``tilt_deg`` from straight down
toward the push direction makes the fingertips the leading point: the hand
trails behind and above them, clear of the face and of the handle above.

The fingertips go to the front panel beside the handle (``lateral_offset_m`` off
the drawer's centre line, at ``push_height_m`` above the support), then stream in
a straight line along the push direction to ``overshoot_m`` past the cabinet
face. The drawer's own end stop ends the push before that, so the line is
expected to stall against the stop; the stall is what is reported, not raised.
Then the hand backs out along the same line and up.

``fingertip_m`` is the hand-to-fingertip distance along the approach axis
(the frame ``robot.go_to_pose`` drives is the hand's).
"""

from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from gap_core.errors import PlanningFailed
from gap_core.types import Se3Pose


class Output(TypedDict):
    tip_reached: dict[str, float]
    past_face_m: float
    push_note: str


def _vec(v: Any) -> np.ndarray:
    if isinstance(v, dict):
        return np.array([v["x"], v["y"], v["z"]], dtype=np.float64)
    return np.asarray(v, dtype=np.float64).reshape(3)


def _go(ctx: NodeContext, linear: bool, pose: Se3Pose, tip: np.ndarray, tip_now, tol: float, what: str) -> None:
    """One servo leg; a stall close enough to the goal counts as arrival (the servo stops a few mm short)."""
    try:
        if linear:
            ctx.tool("robot.go_to_pose_cartesian", pose=pose)
        else:
            ctx.tool("robot.go_to_pose", pose=pose)
    except Exception as exc:
        at = tip_now()
        if np.linalg.norm(at - tip) > tol:
            raise PlanningFailed(f"{what}: fingertip at {at.round(3).tolist()}, wanted {tip.round(3).tolist()}: {exc}")


def run(
    ctx: NodeContext,
    front_point: Any,
    face_point: Any,
    facing: Any,
    support_z: float,
    heading_deg: float = -90.0,
    tilt_deg: float = 55.0,
    lateral_offset_m: float = 0.07,
    push_height_m: float = 0.025,
    standoff_m: float = 0.03,
    high_m: float = 0.17,
    overshoot_m: float = 0.05,
    hold_steps: int = 8,
    fingertip_m: float = 0.12,
    tol_m: float = 0.02,
) -> Output:
    f = _vec(facing)
    f[2] = 0.0
    f /= np.linalg.norm(f)
    push = -f                                            # into the cabinet
    lat = np.array([-f[1], f[0], 0.0])
    t = np.radians(tilt_deg)
    a = np.sin(t) * push + np.cos(t) * np.array([0.0, 0.0, -1.0])
    rot = ctx.tool("robot.grasp_frame", approach={"x": float(a[0]), "y": float(a[1]), "z": float(a[2])},
                   close_heading_deg=heading_deg)["rotation"]
    front, face = _vec(front_point), _vec(face_point)
    # push on the side of the centre line away from the arm's base: clear of the handle, and
    # the trailing hand stays off whatever stands between the arm and the cabinet
    out = front[:2] + lateral_offset_m * lat[:2]
    side = 1.0 if np.linalg.norm(out) >= np.linalg.norm(front[:2] - lateral_offset_m * lat[:2]) else -1.0
    base = front.copy()
    base[:2] = front[:2] + side * lateral_offset_m * lat[:2]
    tip_z = float(support_z) + push_height_m

    def hand_for(tip: np.ndarray) -> Se3Pose:
        h = tip - fingertip_m * a
        return {"position": {"x": float(h[0]), "y": float(h[1]), "z": float(h[2])}, "rotation": rot}

    def tip_now() -> np.ndarray:
        return _vec(ctx.tool("robot.get_ee_pose")["pose"]["position"]) + fingertip_m * a

    _grip_until_still(ctx, True, 8)
    # pitch the hand high above the push start (so the swing never sweeps the fingers through
    # the front panel), then go straight down in front of the panel: the trailing wrist stays
    # as close to the cabinet as the tilt allows
    start = base - standoff_m * push
    start[2] = tip_z
    high = start.copy()
    high[2] = tip_z + high_m
    _go(ctx, False, hand_for(high), high, tip_now, 0.03, "push high")
    _go(ctx, True, hand_for(start), start, tip_now, tol_m, "push start")
    goal = face + overshoot_m * push
    goal = start + ((goal - start) @ push) * push        # straight along the push line
    note = "reached"
    try:
        ctx.tool("robot.go_to_pose_cartesian", pose=hand_for(goal))
    except Exception as exc:
        note = f"stalled: {str(exc)[:160]}"
    ctx.tool("robot.wait_steps", steps=hold_steps)        # keep pressing against the stop
    reached = tip_now()
    past = float((reached - face) @ push)
    # back out along the push line, then up, so the scene camera sees the drawer again
    back = reached - 0.06 * push
    back[2] = tip_z + 0.08
    try:
        ctx.tool("robot.go_to_pose_cartesian", pose=hand_for(back))
    except Exception:
        pass
    away = back.copy()
    away[2] = float(support_z) + 0.30
    try:
        ctx.tool("robot.go_to_pose_cartesian", pose=hand_for(away))
    except Exception:
        pass
    return {"tip_reached": {"x": float(reached[0]), "y": float(reached[1]), "z": float(reached[2])},
            "past_face_m": past, "push_note": note}


def _grip_until_still(ctx, close, max_steps, tol_m=0.0004, min_steps=2):
    """v1: command the gripper until the fingers stop moving (capped at the old fixed hold)."""
    tool = "robot.close_gripper" if close else "robot.open_gripper"
    def gap():
        try:
            p = ctx.tool("robot.get_observation")["arms"][0].get("proprio_state")
            return float(p[-2]) - float(p[-1])
        except Exception:  # noqa: BLE001
            return None
    prev = gap()
    for n in range(1, int(max_steps) + 1):
        ctx.tool(tool, settle_steps=1)
        g = gap()
        if n >= min_steps and g is not None and prev is not None and abs(g - prev) < tol_m:
            break
        prev = g
