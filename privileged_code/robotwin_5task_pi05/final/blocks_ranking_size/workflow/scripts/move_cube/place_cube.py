"""Carry the held cube to its goal slot in the row, set it down, release and retreat.

The goal is the plan's slot for this cube's rank. The hand travels at carry
height and descends until the cube's base is a few millimetres above the table
(the grasp height above the cube's centre is preserved, so the commanded
gripper-centre height is the grasp height plus that clearance), opens, rises
straight up, and returns the arm to its start pose so it is out of the other
arm's way.

Wrist heading: the jaws open along the hand's closing axis, and opened toward
a neighbour they shove it (measured over the 200 development scenes: every
cube already in the row was pushed 1-3 cm along the row when the next one was
released with the jaws along x). So the hand first sets the cube down with the
jaws across the row (yaw +-90; the cube, held square to the jaws, still lands
square to the row), then falls back to yaw 0 and +-40.

Arrival is checked on the hand's own reading (robot.get_tcp_pose): the arm can
land centimetres off a pose near the edge of its reach while the planner
reports success. So the hand re-aims by the measured miss above the slot and
again at the bottom; a heading that still lands more than 6 mm off, or that the
planner refuses, is abandoned for the next one (backing up first). If none
lands within tolerance the best one is used. Nothing after the release raises:
the cube is down.
"""

import json
import logging
import math
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)

TABLE_Z = 0.74
TCP_OFFSET = 0.12
# end-pose axes for "fingers pointing down": x = -z_world, y = -x_world, z = +y_world
R_DOWN = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]])
# planned-path budgets: a lift / descent / re-aim takes ~15-25 frames, a transit ~30-45
LOCAL = 45.0
TRANSIT = 90.0


class Output(TypedDict):
    goal: dict
    miss_m: float
    yaw_deg: float
    frames: int


def down_rotation(yaw_deg: float, pitch_deg: float = 0.0) -> dict[str, float]:
    """Fingers down, turned yaw_deg about the vertical; pitch_deg < 0 tips the fingers toward the
    hand's forward side about the closing axis (the jaws stay on the same two faces)."""
    r = (Rotation.from_euler("z", math.radians(yaw_deg)).as_matrix() @ R_DOWN
         @ Rotation.from_euler("y", math.radians(pitch_deg)).as_matrix())
    x, y, z, w = Rotation.from_matrix(r).as_quat()
    return {"w": float(w), "x": float(x), "y": float(y), "z": float(z)}


def ee_pose(x: float, y: float, tcp_z: float, yaw_deg: float, pitch_deg: float = 0.0) -> dict[str, Any]:
    """End pose whose gripper centre (0.12 m out along the fingers) is at (x, y, tcp_z)."""
    rot = down_rotation(yaw_deg, pitch_deg)
    f = Rotation.from_quat([rot["x"], rot["y"], rot["z"], rot["w"]]).as_matrix()[:, 0]
    return {"position": {"x": x - TCP_OFFSET * f[0], "y": y - TCP_OFFSET * f[1], "z": tcp_z - TCP_OFFSET * f[2]},
            "rotation": rot}


def _turned(pose: dict[str, Any], dyaw_deg: float) -> dict[str, Any]:
    """The same pose turned about the world vertical by dyaw_deg (fingers stay pointing down)."""
    q = pose["rotation"]
    r = Rotation.from_euler("z", math.radians(dyaw_deg)) * Rotation.from_quat([q["x"], q["y"], q["z"], q["w"]])
    x, y, z, w = r.as_quat()
    return {"position": dict(pose["position"]), "rotation": {"w": float(w), "x": float(x), "y": float(y), "z": float(z)}}


def _nudged(pose: dict[str, Any], dx: float = 0.0, dy: float = 0.0, dz: float = 0.0) -> dict[str, Any]:
    p = pose["position"]
    return {"position": {"x": p["x"] + dx, "y": p["y"] + dy, "z": p["z"] + dz}, "rotation": dict(pose["rotation"])}


def _variants(pose: dict[str, Any]) -> list[dict[str, Any]]:
    """Near-identical goals for when the planner refuses one: a few mm higher, a few degrees turned,
    a few mm aside. RoboTwin's planner is stochastic and refuses poses it accepted before."""
    out = [_nudged(pose, dz=dz) for dz in (0.004, 0.008)]
    out += [_turned(pose, d) for d in (3.0, -3.0, 6.0, -6.0)]
    out += [_nudged(pose, dx=dx, dy=dy) for dx, dy in ((0.003, 0), (-0.003, 0), (0, 0.003), (0, -0.003))]
    return out


def _estimate(ctx: NodeContext, arm: int, pose: dict[str, Any]) -> float | None:
    """Frames the planner expects for this motion from here (None: unreachable)."""
    try:
        r = ctx.tool("robot.plan_to_pose", arm_id=arm, pose=pose)
    except Exception:  # noqa: BLE001
        return None
    if not isinstance(r, dict) or not r.get("reachable", False):
        return None
    return float(r.get("frames_estimate") or 0.0)


def move(ctx: NodeContext, arm: int, poses: list, tries: int = 3, jitter: bool = True,
         max_frames: float | None = None) -> int:
    """Go to the first pose of `poses` the planner finds a path to (each tried `tries` times).

    A failed plan moves nothing, so retrying is safe. The later poses are the caller's
    fallbacks; when all of them are refused, near-identical variants of the first are tried.
    With `max_frames` (short local moves: a lift, a descent, a re-aim) a candidate whose
    planned path is much longer than such a move needs is skipped: that is the planner
    switching to another arm configuration, a swing whose path it does not check against
    the cubes (it once swept a placed cube off the table). If every candidate is long, the
    shortest is taken. Returns the index of the pose used (variants count as the first).
    """
    cands = list(enumerate(poses))
    if jitter:
        cands += [(0, v) for v in _variants(poses[0])]
    last = None
    if max_frames is not None:
        est = []
        for i, pose in cands:
            for _ in range(2):
                e = _estimate(ctx, arm, pose)
                if e is not None:
                    break
            if e is None:
                continue
            if e <= max_frames:
                try:
                    ctx.tool("robot.go_to_pose", arm_id=arm, pose=pose)
                    return i
                except Exception as ex:  # noqa: BLE001
                    last = ex
                    continue
            est.append((e, i, pose))
        for e, i, pose in sorted(est, key=lambda t: t[0]):
            try:
                ctx.tool("robot.go_to_pose", arm_id=arm, pose=pose)
                log.warning("long local move", extra={"data": {"frames_estimate": e, "max_frames": max_frames}})
                return i
            except Exception as ex:  # noqa: BLE001
                last = ex
        raise RuntimeError(f"planner found no path to any of {len(poses)} poses (and their variants) "
                           f"for arm {arm}: {last}")
    for n, (i, pose) in enumerate(cands):
        for _ in range(tries if n < len(poses) else 1):
            try:
                ctx.tool("robot.go_to_pose", arm_id=arm, pose=pose)
                return i
            except Exception as ex:  # noqa: BLE001
                last = ex
    raise RuntimeError(f"planner found no path to any of {len(poses)} poses (and their variants) "
                       f"for arm {arm}: {last}")


def _miss(ctx: NodeContext, arm: int, gx: float, gy: float) -> tuple[float, float]:
    """Target minus the gripper centre the arm actually reached (its own reading), in x and y."""
    p = ctx.tool("robot.get_tcp_pose", arm_id=arm)["pose"]["position"]
    return (gx - p["x"], gy - p["y"])


def _settle_at(ctx, arm, gx, gy, z, yaw, aim, tol, rounds, pitch=0.0):
    """Command (aim) at height z, then re-aim by the measured miss up to `rounds` times."""
    ax, ay = aim
    err = _miss(ctx, arm, gx, gy)
    for _ in range(rounds):
        if math.hypot(*err) <= tol:
            break
        ax, ay = ax + err[0], ay + err[1]
        move(ctx, arm, [ee_pose(ax, ay, z, yaw, pitch)], max_frames=LOCAL)
        err = _miss(ctx, arm, gx, gy)
    return (ax, ay), err


def _try(ctx, fn, *a, **k):
    try:
        return fn(*a, **k)
    except Exception as e:  # noqa: BLE001
        log.warning("motion after release failed", extra={"data": {"error": str(e)[:200]}})
        return None


def run(ctx: NodeContext, grasp: str, plan: str, drop_clearance_m: float = 0.006,
        lift_m: float = 0.12, tol_m: float = 0.006, go_home: bool = True) -> Output:
    grasp = json.loads(grasp) if isinstance(grasp, str) else grasp
    plan = json.loads(plan) if isinstance(plan, str) else plan
    arm = int(grasp["arm_id"])
    cube = grasp["cube"]
    goal = plan["goals"][cube["rank"]]
    gx, gy = goal["x"], goal["y"]
    carry_z = TABLE_Z + 0.066 + lift_m
    floor_z = TABLE_Z + 0.066 + 0.015 + cube["side"] / 2
    tcp_place_z = grasp["tcp_grasp_z"] + drop_clearance_m
    heights = (carry_z, (carry_z + floor_z) / 2, floor_z)
    pitch = float(grasp.get("pitch_deg", 0.0))  # keep the grasp's tip so the held cube stays level
    turn = 1.0 if arm == 1 else -1.0
    yaws = [90.0 * turn, -90.0 * turn, 0.0, 40.0 * turn, -40.0 * turn]

    tried = []
    best = None
    for yaw in yaws:
        try:
            used = move(ctx, arm, [ee_pose(gx, gy, z, yaw, pitch) for z in heights], max_frames=TRANSIT)
            above_z = heights[used]
            aim, err_above = _settle_at(ctx, arm, gx, gy, above_z, yaw, (gx, gy), 0.003, 2, pitch)
            move(ctx, arm, [ee_pose(aim[0], aim[1], tcp_place_z, yaw, pitch)], max_frames=LOCAL)
            aim, err = _settle_at(ctx, arm, gx, gy, tcp_place_z, yaw, aim, tol_m, 1, pitch)
        except Exception as e:  # noqa: BLE001  -- refused at this heading: back up, next heading
            tried.append({"yaw": yaw, "error": str(e)[:160]})
            _try(ctx, move, ctx, arm, [ee_pose(gx, gy, z, yaw, pitch) for z in heights])
            continue
        miss = math.hypot(*err)
        tried.append({"yaw": yaw, "miss_above": err_above, "miss_down": err, "aim": aim})
        if best is None or miss < best[0]:
            best = (miss, yaw, aim)
        if miss <= tol_m:
            break
        move(ctx, arm, [ee_pose(aim[0], aim[1], z, yaw, pitch) for z in heights], max_frames=LOCAL)  # back up
    if best is None:
        raise RuntimeError(f"no heading reached the {cube['rank']} slot ({gx:.3f}, {gy:.3f}): {tried}")
    miss, yaw, aim = best
    if tried[-1].get("yaw") != yaw or "error" in tried[-1]:  # go back to the best heading found
        move(ctx, arm, [ee_pose(aim[0], aim[1], z, yaw, pitch) for z in heights], max_frames=TRANSIT)
        move(ctx, arm, [ee_pose(aim[0], aim[1], tcp_place_z, yaw, pitch)], max_frames=LOCAL)
        miss = math.hypot(*_miss(ctx, arm, gx, gy))
    ctx.tool("robot.open_gripper", arm_id=arm)
    # the cube is down: from here nothing raises
    _try(ctx, move, ctx, arm, [ee_pose(aim[0], aim[1], z, yaw, pitch) for z in heights]
         + [ee_pose(aim[0], aim[1], tcp_place_z + 0.04, yaw, pitch)], max_frames=LOCAL)
    if go_home and _try(ctx, ctx.tool, "robot.go_home", arm_id=arm) is None:
        _try(ctx, ctx.tool, "robot.go_home", arm_id=arm)
    frames = ctx.tool("robot.get_frame_count")["frames"]
    log.info("place", extra={"data": {"arm": arm, "goal": goal, "tcp_place_z": tcp_place_z, "frames": frames,
                                      "tried": tried, "miss_m": miss, "yaw": yaw}})
    return {"goal": goal, "miss_m": float(miss), "yaw_deg": float(yaw), "frames": frames}
