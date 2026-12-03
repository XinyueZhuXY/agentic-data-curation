"""Choose and build both arms' bottle grasp, lift and carry end poses.

Each hand comes at its bottle level from the robot side, its end frame's +x
(out through the fingers) on the line from the arm's shoulder to the bottle.
The aloha jaws open along the end frame's y (horizontal at this rotation;
the wrist camera's depth puts a fingertip at y = +0.045 m, x = 0.13-0.16 m),
so they close across the bottle body (6.4-6.8 cm across between 0.10 and
0.17 m up). The gripper centre (TCP, 0.12 m along +x) is put ``depth_m``
short of the measured axis, ``height`` above the table. A pitched hand
(20-40 deg) reaches everywhere low on the bottle but its housing strikes
the bottle's upper half and tips it; a level hand on the upper body does
not. RoboTwin's planner is asked (``robot.plan_to_pose``, nothing moves)
for the stand-off -- the same pose backed off along the approach -- and the
grasp, over a ladder that tries level first, then the least pitch that
reaches. Lift raises the TCP straight up; carry translates the bottle axis to
its target with the grasp rotation held, so the bottle stays upright.
"""

import logging
import math
from typing import TypedDict

from gap import NodeContext
from gap_core.types import OrientedBoundingBox, Se3Pose

log = logging.getLogger(__name__)
TCP_OFFSET = 0.12


class Output(TypedDict):
    left_pregrasp: Se3Pose
    right_pregrasp: Se3Pose
    left_grasp: Se3Pose
    right_grasp: Se3Pose
    left_lift: Se3Pose
    right_lift: Se3Pose
    left_carry: Se3Pose
    right_carry: Se3Pose
    chosen: dict


def _qmul(a: tuple, b: tuple) -> tuple:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return (w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2)


def _quat(yaw: float, pitch: float) -> dict:
    """R = Rz(yaw) Ry(pitch): +x along (cos p cos y, cos p sin y, -sin p), y stays horizontal."""
    w, x, y, z = _qmul((math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)),
                       (math.cos(pitch / 2), 0.0, math.sin(pitch / 2), 0.0))
    return {"w": w, "x": x, "y": y, "z": z}


def _axis(yaw: float, pitch: float) -> tuple:
    return (math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), -math.sin(pitch))


def _pose(tcp: tuple, yaw: float, pitch: float) -> dict:
    a = _axis(yaw, pitch)
    return {"position": {"x": tcp[0] - TCP_OFFSET * a[0], "y": tcp[1] - TCP_OFFSET * a[1],
                         "z": tcp[2] - TCP_OFFSET * a[2]},
            "rotation": _quat(yaw, pitch)}


def _reachable(ctx: NodeContext, arm_id: int, pose: dict) -> bool:
    try:
        res = ctx.tool("robot.plan_to_pose", arm_id=arm_id, pose=pose)
    except Exception:  # noqa: BLE001 - a planner refusal is an answer, not an error
        return False
    return bool(res.get("reachable")) if isinstance(res, dict) else bool(res)


def run(
    ctx: NodeContext,
    left_obb: OrientedBoundingBox,
    right_obb: OrientedBoundingBox,
    table_z: float = 0.74,
    shoulder_x: float = 0.30,
    shoulder_y: float = -0.55,
    max_yaw_dev_deg: float = 35.0,
    heights: tuple = (0.15, 0.13, 0.165, 0.11),
    pitches_deg: tuple = (0.0, 10.0, 20.0, 30.0),
    depth_m: float = 0.01,
    standoff_m: float = 0.11,
    lift_m: float = 0.08,
    carry_x: float = 0.085,
    carry_y: float = -0.10,
    carry_lift_m: float = 0.08,  # v2: carry level at lift height (was 0.15): smaller, mostly horizontal motion; success needs ~3 cm
) -> Output:
    out: dict = {}
    chosen = {}
    for side, arm_id, obb, sx in (("left", 0, left_obb, -shoulder_x), ("right", 1, right_obb, shoulder_x)):
        bx, by = float(obb["center"]["x"]), float(obb["center"]["y"])
        dev = math.radians(max_yaw_dev_deg)
        yaw_sh = min(max(math.atan2(by - shoulder_y, bx - sx), math.pi / 2 - dev), math.pi / 2 + dev)
        tried = []
        pick = None
        for p_deg in pitches_deg:
            for h in heights:
                for yaw in (yaw_sh, math.pi / 2):
                    p = math.radians(p_deg)
                    a = _axis(yaw, p)
                    tcp = (bx - depth_m * a[0], by - depth_m * a[1], table_z + h)
                    pre = tuple(tcp[i] - standoff_m * a[i] for i in range(3))
                    ok = _reachable(ctx, arm_id, _pose(pre, yaw, p)) and _reachable(ctx, arm_id, _pose(tcp, yaw, p))
                    tried.append((h, p_deg, round(math.degrees(yaw), 1), ok))
                    if ok:
                        pick = (h, p, yaw, tcp, pre)
                        break
                if pick:
                    break
            if pick:
                break
        if pick is None:
            raise RuntimeError(f"{side} bottle at ({bx:.3f}, {by:.3f}): no reachable stand-off + grasp among "
                               f"{len(tried)} candidates {tried}")
        h, p, yaw, tcp, pre = pick
        out[f"{side}_pregrasp"] = _pose(pre, yaw, p)
        out[f"{side}_grasp"] = _pose(tcp, yaw, p)
        out[f"{side}_lift"] = _pose((tcp[0], tcp[1], tcp[2] + lift_m), yaw, p)
        tx = -carry_x if side == "left" else carry_x
        out[f"{side}_carry"] = _pose((tx, carry_y, tcp[2] + carry_lift_m), yaw, p)
        chosen[side] = {"height_m": h, "pitch_deg": math.degrees(p), "yaw_deg": math.degrees(yaw),
                        "bottle_xy": [bx, by], "tries": len(tried)}
    out["chosen"] = chosen
    log.info("grasp plan", extra={"data": chosen})
    return out
