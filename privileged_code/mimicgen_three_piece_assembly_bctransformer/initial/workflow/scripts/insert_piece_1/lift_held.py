"""Reach-aware lift of the held object to the carry height.

A straight vertical lift at the far edge of the workspace (radius ~0.77 m
from the arm column) straightens the elbow onto robot0_joint4's upper stop,
after which the OSC servo cannot pull the hand back (measured: dev seeds
8200019/8200025).  So the lift is two legs:

1. a short vertical rise (`first_rise_m`) that only breaks contact with the
   table/neighbours, bringing the wrist toward shoulder height;
2. one diagonal leg to the carry height whose xy is pulled radially inward to
   `max_radius_m` when the part starts farther out.  The inward direction is
   checked against the footprints of the other task bodies (the leg starts
   low), and rotated +-30/60 deg when it would sweep over one.
"""
import logging
import math
from typing import TypedDict

from gap import NodeContext

logger = logging.getLogger(__name__)


class Output(TypedDict):
    held_root_z: float
    lifted_m: float
    inward_m: float


def _seg_dist(px, py, ax, ay, bx, by):
    vx, vy = bx - ax, by - ay
    L2 = vx * vx + vy * vy
    t = 0.0 if L2 < 1e-12 else max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / L2))
    return math.hypot(px - (ax + t * vx), py - (ay + t * vy))


def _try(ctx, pose, tol, n=60):
    try:
        ctx.tool("robot.go_to_pose", pose=pose, tolerance=tol, max_steps=int(n))
    except Exception as exc:  # noqa: BLE001 - a stall is verified from state below
        logger.warning("stall", extra={"data": {"msg": str(exc)[:600]}})



def _carrot(ctx, goal_xyz, rot, step_m=0.03, ticks=2, max_iter=60):
    """Velocity-limited straight-line approach: the servo goal advances
    `step_m` ahead of the live hand every `ticks` control steps (ramped), so a
    part hanging in the jaws is not swung by a saturated start."""
    s0 = ctx.tool("robot.get_ee_pose")["pose"]["position"]
    p0 = [float(s0[k]) for k in "xyz"]
    d = math.sqrt(sum((goal_xyz[i] - p0[i]) ** 2 for i in range(3)))
    if d <= 2 * step_m:
        return
    u = [(goal_xyz[i] - p0[i]) / d for i in range(3)]
    for k in range(1, max_iter + 1):
        cur = ctx.tool("robot.get_ee_pose")["pose"]["position"]
        prog = sum((float(cur[c]) - p0[i]) * u[i] for i, c in enumerate("xyz"))
        if prog >= d - step_m:
            break
        ahead = min(d, prog + step_m * min(1.0, 0.35 * k))
        g = [p0[i] + u[i] * ahead for i in range(3)]
        try:
            ctx.tool("robot.go_to_pose", pose={"position": {"x": g[0], "y": g[1], "z": g[2]}, "rotation": rot},
                     max_steps=int(ticks))
        except Exception as exc:  # noqa: BLE001
            logger.warning("carrot stall", extra={"data": {"msg": str(exc)[:200]}})


def run(ctx: NodeContext, held_name: str, carry_root_z: float, close_heading_deg: float,
        obstacles: list | None = None, first_rise_m: float = 0.05, max_radius_m: float = 0.62,
        clearance_m: float = 0.15) -> Output:
    # Keep the hand's measured grasp rotation (it may be tilted for reach);
    # close_heading_deg is kept for interface compatibility only.
    rotation = dict(ctx.tool("robot.get_ee_pose")["pose"]["rotation"])
    ee = ctx.tool("robot.get_ee_pose")["pose"]["position"]
    z0 = float(ctx.tool("sim.get_object_pose", object_name=held_name)["pose"]["position"]["z"])
    off_z = float(ee["z"]) - z0
    x0, y0, zee = float(ee["x"]), float(ee["y"]), float(ee["z"])
    r = math.hypot(x0, y0)
    gx, gy, inward = x0, y0, 0.0
    if r > max_radius_m:
        obs = []
        for name in obstacles or []:
            p = ctx.tool("sim.get_object_pose", object_name=name)["pose"]["position"]
            obs.append((float(p["x"]), float(p["y"])))
        base_ang = math.atan2(-y0, -x0)  # toward the arm column
        need = r - max_radius_m
        chosen = None
        for dang in (0.0, 30.0, -30.0, 60.0, -60.0):
            a = base_ang + math.radians(dang)
            step = need / max(math.cos(math.radians(dang)), 0.3)
            bx, by = x0 + step * math.cos(a), y0 + step * math.sin(a)
            if all(_seg_dist(ox, oy, x0, y0, bx, by) > clearance_m for ox, oy in obs):
                chosen = (bx, by, dang)
                break
        logger.info("lift_plan", extra={"data": {"r": r, "chosen": chosen, "obs": obs}})
        if chosen is not None:
            gx, gy = chosen[0], chosen[1]
            inward = math.hypot(gx - x0, gy - y0)
            # leg 1 (far reach): near-horizontal pull inward while the elbow still
            # has margin; lifting first is what traps joint4 on its stop
            _try(ctx, {"position": {"x": x0, "y": y0, "z": zee + first_rise_m}, "rotation": rotation}, 0.012, 10)
            _try(ctx, {"position": {"x": gx, "y": gy, "z": zee + first_rise_m}, "rotation": rotation}, 0.012, 18)
        else:
            _try(ctx, {"position": {"x": x0, "y": y0, "z": zee + 0.03}, "rotation": rotation}, 0.012, 15)
    else:
        _try(ctx, {"position": {"x": x0, "y": y0, "z": zee + 0.03}, "rotation": rotation}, 0.012, 15)
    # leg 2: up to the carry height
    _try(ctx, {"position": {"x": gx, "y": gy, "z": carry_root_z + off_z}, "rotation": rotation}, 0.01, 18)
    z1 = float(ctx.tool("sim.get_object_pose", object_name=held_name)["pose"]["position"]["z"])
    logger.info("lift", extra={"data": {"z0": z0, "z1": z1, "r0": r}})
    if z1 - z0 < 0.02:
        raise RuntimeError(f"object did not lift with the hand: dz={z1 - z0:.4f} m")
    return {"held_root_z": z1, "lifted_m": z1 - z0, "inward_m": inward}
