"""Push a carton that stands in the hand's way away from the box to be packed.

Used when no grasp heading or slide leaves both the finger sweeps and the
hand housing clear of taller things (``compute_grasp`` routes ``blocked`` and
plans the push from the scene camera's points). The hand turns its closing
axis across the push direction - fingers and housing then form a 21 cm wide
paddle - comes down above the box at ``pad_height_m`` over the table (above
the box, below the carton's top), sweeps ``stroke_m`` along the push
direction so the carton slides or topples away, and rises back to hover.
Every leg is best-effort: a servo that stalls against the carton has still
pushed it. The survey then looks again.

When what blocks a finger is the other flat box lying alongside (nothing tall
in the way), there is no gap to put a finger in: the jaws close, the
fingertips press on this box's top and slide it ``drag_m`` away from its
neighbour instead.
"""

import logging
import math
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

logger = logging.getLogger(__name__)


class Output(TypedDict):
    pushed: bool
    evidence: str


def _wrap(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


def _move(ctx: NodeContext, x: float, y: float, z: float, rotation: dict) -> str:
    try:
        ctx.tool("robot.go_to_pose_cartesian",
                 pose={"position": {"x": float(x), "y": float(y), "z": float(z)}, "rotation": rotation})
        return "ok"
    except Exception as exc:  # noqa: BLE001
        return "stalled: " + str(exc)[:120]


def run(
    ctx: NodeContext,
    push_plan: dict[str, Any],
    hand_to_pad_m: float = 0.107,
    pad_height_m: float = 0.09,
    stroke_m: float = 0.13,
    hover_z: float = 0.31,
    drag_m: float = 0.035,
    press_m: float = 0.004,
) -> Output:
    sx, sy = push_plan["start"]
    dx, dy = push_plan["dir"]
    # sweep at about 60 % of the obstacle's height (a standing carton is
    # tipped over, one lying down is shoved), never lower than just above the box
    obst = float(push_plan.get("obstacle_top_h", 0.15))
    item = float(push_plan.get("item_top_h", 0.03))
    pad_h = max(item + 0.008, min(pad_height_m, 0.6 * obst))
    hand_z = float(push_plan["table_z"]) + pad_h + hand_to_pad_m
    # closing axis across the push: heading = push heading + 90, on the branch
    # that keeps the wrist joint nearest the middle of its travel
    here = ctx.tool("robot.get_ee_pose")["pose"]
    r = here["rotation"]
    r_here = Rotation.from_quat([r["x"], r["y"], r["z"], r["w"]]).as_matrix()
    h_now = math.degrees(math.atan2(r_here[1, 0], r_here[0, 0]))
    q_last, lo_last, hi_last = 0.0, -2.9, 2.9
    try:
        last = ctx.tool("robot.get_joint_state").get("joints", [])[-1]
        q_last, lo_last, hi_last = float(last["position"]), float(last["limit"]["lower"]), float(last["limit"]["upper"])
    except Exception:  # noqa: BLE001
        pass
    want = math.degrees(math.atan2(dy, dx)) + 90.0
    d0 = _wrap(want - h_now)
    best = min((d0, d0 - 180.0 if d0 > 0 else d0 + 180.0),
               key=lambda d: abs(q_last - math.radians(d) - 0.5 * (lo_last + hi_last)))
    heading = _wrap(h_now + best)
    down = Rotation.from_euler("z", heading, degrees=True).as_matrix() @ np.diag([1.0, -1.0, -1.0])
    x, y, z, w = Rotation.from_matrix(down).as_quat()
    rot = {"w": float(w), "x": float(x), "y": float(y), "z": float(z)}
    log = []
    if push_plan.get("mode") == "drag":
        # the blocker is the other flat box lying against this one: close the
        # jaws, press the fingertips on this box's top and slide it away
        bx, by = push_plan["box_xy"]
        _grip_until_still(ctx, True, 10)
        log.append(_move(ctx, bx, by, hover_z, rot))
        log.append(_move(ctx, bx, by, float(push_plan["press_hand_z"]) - press_m, rot))
        log.append(_move(ctx, bx - dx * drag_m, by - dy * drag_m, float(push_plan["press_hand_z"]) - press_m, rot))
        cur = ctx.tool("robot.get_ee_pose")["pose"]["position"]
        log.append(_move(ctx, float(cur["x"]), float(cur["y"]), hover_z, rot))
        ev = f"dragged the box at ({bx:.3f}, {by:.3f}) {drag_m * 1000:.0f} mm along ({-dx:.2f}, {-dy:.2f}): {log}"
        logger.info("[push] " + ev)
        return {"pushed": True, "evidence": ev}
    log.append(_move(ctx, sx, sy, hover_z, rot))
    log.append(_move(ctx, sx, sy, hand_z, rot))
    log.append(_move(ctx, sx + dx * stroke_m, sy + dy * stroke_m, hand_z, rot))
    cur = ctx.tool("robot.get_ee_pose")["pose"]["position"]
    log.append(_move(ctx, float(cur["x"]), float(cur["y"]), hover_z, rot))
    ev = (f"pushed obstacle at {push_plan.get('obstacle_xy')} along ({dx:.2f}, {dy:.2f}) from ({sx:.3f}, {sy:.3f}) "
          f"at hand z {hand_z:.3f}: {log}")
    logger.info("[push] " + ev)
    return {"pushed": True, "evidence": ev}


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
