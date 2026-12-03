"""Lower the held part onto its seat in two stages.

Stage 1 stops `pre_gap_m` above the goal height and re-nulls the part's xy
error against the live target (the OSC descent drifts a few mm sideways,
enough to catch a 6 mm-clearance rim); stage 2 lowers to the goal, which is
set just above the measured rest height so the servo stops on tolerance
instead of stalling for 25 ticks against the support.  Every leg is capped
at `max_steps` ticks.
"""
import logging
from typing import TypedDict

from gap import NodeContext

logger = logging.getLogger(__name__)


class Output(TypedDict):
    held_root_z_rel: float
    place_position: dict


def _pos(ctx, name):
    p = ctx.tool("sim.get_object_pose", object_name=name)["pose"]["position"]
    return float(p["x"]), float(p["y"]), float(p["z"])


def _go(ctx, pose, tol, max_steps):
    try:
        ctx.tool("robot.go_to_pose", pose=pose, tolerance=float(tol), max_steps=int(max_steps))
    except Exception as exc:  # noqa: BLE001 - stall on contact is expected; verified from state
        logger.warning("stall", extra={"data": {"msg": str(exc)[:500]}})


def run(ctx: NodeContext, held_name: str, target_name: str, close_heading_deg: float,
        goal_root_z_above_target: float, tolerance: float = 0.004, pre_gap_m: float = 0.02,
        max_steps: int = 60) -> Output:
    ee = ctx.tool("robot.get_ee_pose")["pose"]
    rotation = dict(ee["rotation"])
    hist = []
    for stage, gap_m in enumerate((pre_gap_m, 0.0)):
        e = ctx.tool("robot.get_ee_pose")["pose"]["position"]
        hx, hy, hz = _pos(ctx, held_name)
        tx, ty, tz = _pos(ctx, target_name)
        off_z = float(e["z"]) - hz
        goal = {"position": {"x": float(e["x"]) + (tx - hx), "y": float(e["y"]) + (ty - hy),
                             "z": tz + goal_root_z_above_target + gap_m + off_z}, "rotation": rotation}
        _go(ctx, goal, tolerance if stage else 0.008, max_steps)
        hist.append({"stage": stage, "dx": tx - hx, "dy": ty - hy})
    hx, hy, hz = _pos(ctx, held_name)
    tx, ty, tz = _pos(ctx, target_name)
    rel = hz - tz
    logger.info("descend_held", extra={"data": {"rel_z": rel, "dxy_final": [tx - hx, ty - hy], "hist": hist}})
    e = ctx.tool("robot.get_ee_pose")["pose"]["position"]
    return {"held_root_z_rel": rel, "place_position": {"x": float(e["x"]), "y": float(e["y"]), "z": float(e["z"])}}
