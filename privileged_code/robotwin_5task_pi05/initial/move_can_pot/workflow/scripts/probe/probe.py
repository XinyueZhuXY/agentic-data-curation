"""Temporary probe: reachability map of the planner around the can."""
from __future__ import annotations

import logging
import math
import time
from typing import Any, TypedDict

from gap import NodeContext

logger = logging.getLogger(__name__)


class Output(TypedDict):
    probe: dict


def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return (w1*w2 - x1*x2 - y1*y2 - z1*z2, w1*x2 + x1*w2 + y1*z2 - z1*y2,
            w1*y2 - x1*z2 + y1*w2 + z1*x2, w1*z2 + x1*y2 - y1*x2 + z1*w2)


def pose(x, y, z, q):
    return {"position": {"x": x, "y": y, "z": z}, "rotation": {"w": q[0], "x": q[1], "y": q[2], "z": q[3]}}


def run(ctx: NodeContext) -> Output:
    out: dict = {}
    can = ctx.tool("sim.get_object_pose", object_name="can")["pose"]["position"]
    arm = 0 if can["x"] < 0 else 1
    out["arm"] = arm
    out["can"] = can
    q0 = (math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4))   # yaw 90: +x of the hand points +y
    rows = []
    t0 = time.time()
    for pitch in (0, 20, 40, 60, 90):
        a = math.radians(pitch)
        qp = qmul((math.cos(-a / 2), math.sin(-a / 2), 0.0, 0.0), q0)
        for dy in (-0.30, -0.20, -0.12):
            for tz in (0.78, 0.82, 0.86, 0.92):
                # TCP target; ee = tcp - 0.12 * approach
                ax, ay, az = 0.0, math.cos(a), -math.sin(a)
                tx, ty = can["x"], can["y"] + dy + 0.12
                ex, ey, ez = tx - 0.12 * ax, ty - 0.12 * ay, tz - 0.12 * az
                try:
                    r = ctx.tool("robot.plan_to_pose", arm_id=arm, pose=pose(ex, ey, ez, qp))
                    rows.append([pitch, round(dy, 2), tz, bool(r.get("reachable")), r.get("frames_estimate")])
                except Exception as exc:  # noqa: BLE001
                    rows.append([pitch, dy, tz, f"ERR {exc}"])
    out["grid"] = rows
    out["grid_seconds"] = time.time() - t0
    # Try executing a few reachable ones (TCP just behind the can, horizontal and pitched)
    tries = []
    for pitch, dy, tz in [(0, -0.12, 0.80), (20, -0.12, 0.80), (40, -0.12, 0.82), (0, -0.20, 0.86)]:
        a = math.radians(pitch)
        qp = qmul((math.cos(-a / 2), math.sin(-a / 2), 0.0, 0.0), q0)
        ty = can["y"] + dy + 0.12
        p = pose(can["x"], ty - 0.12 * math.cos(a), tz + 0.12 * math.sin(a), qp)
        try:
            r = ctx.tool("robot.go_to_pose", arm_id=arm, pose=p)
            js = ctx.tool("robot.get_joint_state", arm_id=arm)
            tries.append([pitch, dy, tz, r.get("frames"), r.get("ee_pose"), js.get("measured")])
        except Exception as exc:  # noqa: BLE001
            tries.append([pitch, dy, tz, f"ERR {exc}"])
    out["tries"] = tries
    out["frames"] = ctx.tool("robot.get_frame_count")
    logger.info("probe", extra={"data": out})
    return {"probe": out}
