"""Slide the held part inward along the table (just above it) to a radius the
arm reaches comfortably, then lower it to rest.  The direction is the
radial-inward one, rotated +-25/50/75 deg when the swept corridor or the drop
spot would come within `clearance_m` of another task body."""
import logging
import math
from typing import TypedDict

from gap import NodeContext

logger = logging.getLogger(__name__)


class Output(TypedDict):
    new_xy: list
    radius_m: float


def _seg_dist(px, py, ax, ay, bx, by):
    vx, vy = bx - ax, by - ay
    L2 = vx * vx + vy * vy
    t = 0.0 if L2 < 1e-12 else max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / L2))
    return math.hypot(px - (ax + t * vx), py - (ay + t * vy))


def _try(ctx, pose, tol, n=60):
    try:
        ctx.tool("robot.go_to_pose", pose=pose, tolerance=tol, max_steps=int(n))
    except Exception as exc:  # noqa: BLE001 - verified from state
        logger.warning("stall", extra={"data": {"msg": str(exc)[:500]}})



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


def run(ctx: NodeContext, held_name: str, obstacles: list, goal_radius_m: float = 0.58,
        rise_m: float = 0.05, clearance_m: float = 0.15,
        spot_obstacles: list | None = None, spot_clearance_m: float = 0.22) -> Output:
    ee = ctx.tool("robot.get_ee_pose")["pose"]
    rot = dict(ee["rotation"])
    x0, y0, z0 = (float(ee["position"][k]) for k in "xyz")
    h = ctx.tool("sim.get_object_pose", object_name=held_name)["pose"]["position"]
    hx, hy = float(h["x"]), float(h["y"])
    rest_z = float(h["z"])
    obs = []
    for name in obstacles:
        p = ctx.tool("sim.get_object_pose", object_name=name)["pose"]["position"]
        obs.append((float(p["x"]), float(p["y"])))
    spot = []
    for name in (spot_obstacles or []):
        p = ctx.tool("sim.get_object_pose", object_name=name)["pose"]["position"]
        spot.append((float(p["x"]), float(p["y"])))
    r = math.hypot(hx, hy)
    base_ang = math.atan2(-hy, -hx)
    chosen = None
    best = None  # fallback: largest spot clearance with a clear corridor
    for goal_r in (goal_radius_m, goal_radius_m + 0.04, goal_radius_m + 0.08):
        for dang in (0, 15, -15, 30, -30, 45, -45, 60, -60, 75, -75, 90, -90):
            a = base_ang + math.radians(dang)
            step = None
            for k in range(1, 60):
                st = 0.01 * k
                if math.hypot(hx + st * math.cos(a), hy + st * math.sin(a)) <= goal_r:
                    step = st
                    break
            if step is None:
                continue
            bx, by = hx + step * math.cos(a), hy + step * math.sin(a)
            # stay on the table, inside the band the reset distribution uses
            # (robot frame: table spans x 0.16..0.96, y +-0.40; parts start |y| < 0.22)
            if abs(by) > 0.25 or not (0.25 < bx < 0.85):
                continue
            # the corridor (at slide height) must clear the tall parts; the drop
            # spot must also clear the base (a part dropped on its ring lands canted)
            if not all(_seg_dist(ox, oy, hx, hy, bx, by) > clearance_m for ox, oy in obs):
                continue
            sc = min([math.hypot(bx - ox, by - oy) for ox, oy in spot] or [1.0])
            if sc > spot_clearance_m:
                chosen = (step * math.cos(a), step * math.sin(a), dang)
                break
            if best is None or sc > best[0]:
                best = (sc, (step * math.cos(a), step * math.sin(a), dang))
        if chosen is not None:
            break
    if chosen is None and best is not None and best[0] > 0.20:
        chosen = best[1]
    logger.info("slide_plan", extra={"data": {"r": r, "chosen": chosen, "obs": obs}})
    if chosen is None:
        # no clear corridor: leave the part where it is (it is released next and
        # re-grasped top-down at its current, marginal radius)
        logger.warning("no clear inward slide; leaving part in place", extra={"data": {"r": r}})
        return {"new_xy": [hx, hy], "radius_m": r}
    dx, dy, _ = chosen
    _try(ctx, {"position": {"x": x0, "y": y0, "z": z0 + rise_m}, "rotation": rot}, 0.01, 12)
    _try(ctx, {"position": {"x": x0 + dx, "y": y0 + dy, "z": z0 + rise_m}, "rotation": rot}, 0.012, 25)
    # lower closed-loop on the PART's own height (the servo leaves a steady
    # offset) until it is within a few mm of where it rested, so the release
    # does not drop it from the 5 cm slide height (a drop lands it canted)
    for _ in range(3):
        hz = float(ctx.tool("sim.get_object_pose", object_name=held_name)["pose"]["position"]["z"])
        gap_z = hz - rest_z
        if gap_z < 0.013:
            break
        e = ctx.tool("robot.get_ee_pose")["pose"]["position"]
        try:
            ctx.tool("robot.go_to_pose", pose={"position": {"x": float(e["x"]), "y": float(e["y"]),
                                                            "z": float(e["z"]) - (gap_z - 0.008)}, "rotation": rot},
                     tolerance=0.004, max_steps=10)
        except Exception as exc:  # noqa: BLE001
            logger.warning("stall", extra={"data": {"msg": str(exc)[:200]}})
    h = ctx.tool("sim.get_object_pose", object_name=held_name)["pose"]["position"]
    nr = math.hypot(float(h["x"]), float(h["y"]))
    logger.info("slid", extra={"data": {"new": h, "r": nr}})
    return {"new_xy": [float(h["x"]), float(h["y"])], "radius_m": nr}
