"""Descend straight onto the cube as re-measured from the hover, close, and lift clear.

The close look (wrist camera, ~0.2 m away) replaces the head-camera estimate
when it agrees with it (same size class, within 25 mm, or 35 mm when the head
camera saw the face cut off) and saw most of the top
face (both rectangle sides at least 60 % of the cube's side; a sliver seen past
the fingers once moved the estimate by 3 cm). The descent is a pure vertical
line from a hover pre-rotated square to the cube's faces.

Arrival is checked on the hand's own reading: far out the arm can land
centimetres off the commanded pose, so it re-aims by the measured miss at the
hover and, after backing up, at the bottom. When the hand still stops more
than 12 mm off (or more than 8 mm high: it would close on the top edge and drop
the cube), or the planner refuses the motion, it rises and re-approaches with
the cube's other face pairs (a different wrist heading is a different arm
configuration), then with the fingers tipped 25 and 40 degrees forward about
the closing axis (the wrist stays nearer the robot, so cubes far out are
reached; the place keeps the same tip so the cube stays level). Only when
every heading fails does it raise (the graph then retries with the other arm).
Then the jaws close and the hand rises above the tallest cube there can be,
with lower or drawn-back lifts as fallbacks.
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
R_DOWN = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]])
# planned-path budgets: a lift / descent / re-aim takes ~15-25 frames, a transit ~30-45
LOCAL = 45.0
TRANSIT = 90.0


class Output(TypedDict):
    arm_id: int
    yaw_deg: float
    pitch_deg: float
    rotation: dict
    tcp_grasp_z: float
    cube: dict
    shift_m: float
    used_close_look: bool
    frames: int
    record: str


def fold(yaw: float) -> float:
    return (yaw + 45.0) % 90.0 - 45.0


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


def _closest(coarse: dict, blobs: list) -> dict | None:
    c = coarse["center"]
    ext = coarse.get("top_extent") or [coarse["side"], coarse["side"]]
    partial = bool(coarse.get("clipped")) or min(ext) < 0.9 * float(coarse["side"])
    agree = 0.035 if partial else 0.025  # a cut-off face in the head camera is only good to ~2 cm
    best = None
    for b in blobs:
        d = math.hypot(b["center"]["x"] - c["x"], b["center"]["y"] - c["y"])
        whole = min(b.get("top_extent") or [b["side"]]) >= 0.6 * b["side"]
        if abs(b["side"] - coarse["side"]) < 0.006 and d < agree and whole and (best is None or d < best[0]):
            best = (d, b)
    return best[1] if best else None


def _approach(ctx, arm, c, hz, tcp_grasp_z, yaw, pitch=0.0):
    """Hover over c at this heading, re-aim, descend, re-aim once; returns (aim, miss_hover, miss_down, dz)."""
    move(ctx, arm, [ee_pose(c["x"], c["y"], hz, yaw, pitch), ee_pose(c["x"], c["y"], hz - 0.025, yaw, pitch)],
         max_frames=TRANSIT)
    ax, ay = c["x"], c["y"]
    miss = _miss(ctx, arm, c["x"], c["y"])
    for _ in range(2):
        if math.hypot(*miss) <= 0.003:
            break
        ax, ay = ax + miss[0], ay + miss[1]
        move(ctx, arm, [ee_pose(ax, ay, hz, yaw, pitch)], max_frames=LOCAL)
        miss = _miss(ctx, arm, c["x"], c["y"])
    move(ctx, arm, [ee_pose(ax, ay, tcp_grasp_z, yaw, pitch)], max_frames=LOCAL)
    miss_down = _miss(ctx, arm, c["x"], c["y"])
    if math.hypot(*miss_down) > 0.005:
        move(ctx, arm, [ee_pose(ax, ay, tcp_grasp_z + 0.04, yaw, pitch)], max_frames=LOCAL)
        ax, ay = ax + miss_down[0], ay + miss_down[1]
        move(ctx, arm, [ee_pose(ax, ay, tcp_grasp_z, yaw, pitch)], max_frames=LOCAL)
        miss_down = _miss(ctx, arm, c["x"], c["y"])
    dz = ctx.tool("robot.get_tcp_pose", arm_id=arm)["pose"]["position"]["z"] - tcp_grasp_z
    return (ax, ay), miss, miss_down, dz


def run(ctx: NodeContext, hover: dict, close_blobs: list, lift_m: float = 0.12,
        min_tcp_above_table_m: float = 0.018, max_miss_m: float = 0.012) -> Output:
    arm = int(hover["arm_id"])
    coarse = hover["cube"]
    yaw0 = float(hover["yaw_deg"])
    near = _closest(coarse, close_blobs or [])
    cube = dict(coarse)
    if near is not None:
        cube.update({"center": near["center"], "side": near["side"], "yaw_deg": near["yaw_deg"],
                     "close_look": True})
    c = cube["center"]
    yaw = fold(float(cube["yaw_deg"]))
    if abs(yaw - yaw0) > 45.0:  # folded across +-45: pick the equivalent closer to the hover heading
        yaw = yaw - 90.0 if yaw > yaw0 else yaw + 90.0
    shift = math.hypot(c["x"] - coarse["center"]["x"], c["y"] - coarse["center"]["y"])
    hz = hover["hover_tcp_z"]
    side = float(cube["side"])
    tcp_grasp_z = max(TABLE_Z + side / 2, TABLE_Z + min_tcp_above_table_m)
    other = yaw - 90.0 if yaw > 0 else yaw + 90.0
    third = other - 180.0 if other > 0 else other + 180.0
    # (heading, pitch): the cube's face pairs first, then the fingers tipped forward (the wrist
    # stays nearer the robot), which reaches cubes far out that a vertical hand stops short of
    headings = [(yaw, 0.0), (other, 0.0), (third, 0.0), (yaw, -25.0), (yaw, -40.0)]
    # the gripper centre stops ~17 mm above the table on a small cube (the fingertips touch);
    # higher than that it would close on the cube's top edge and drop it
    z_ok = max(tcp_grasp_z, TABLE_Z + 0.036) + 0.008
    attempts = []
    done = None
    for yh, ph in headings:
        try:
            aim, miss, miss_down, dz = _approach(ctx, arm, c, hz, tcp_grasp_z, yh, ph)
        except Exception as e:  # noqa: BLE001  -- planner refused every candidate at this heading
            attempts.append({"yaw": yh, "pitch": ph, "error": str(e)[:160]})
            continue
        attempts.append({"yaw": yh, "pitch": ph, "miss_hover": miss, "miss_down": miss_down, "dz": dz})
        if math.hypot(*miss_down) <= max_miss_m and tcp_grasp_z + dz <= z_ok:
            done = (yh, ph, aim, miss, miss_down)
            break
        try:  # stopped short: back up before trying the next heading
            move(ctx, arm, [ee_pose(aim[0], aim[1], hz, yh, ph)], max_frames=LOCAL)
        except Exception:  # noqa: BLE001
            pass
    if done is None:
        raise RuntimeError(f"no heading brought the hand onto the {cube['rank']} cube at "
                           f"({c['x']:.3f}, {c['y']:.3f}): {attempts}")
    yaw, pitch, (ax, ay), miss, miss_down = done
    tcp = ctx.tool("robot.get_tcp_pose", arm_id=arm)["pose"]["position"]
    ctx.tool("robot.close_gripper", arm_id=arm)
    # lift: the held cube's base must clear the tallest cube there can be (66 mm); far
    # forward the arm reaches less high, so lower lifts, then lifts drawn back, are fallbacks
    carry_z = TABLE_Z + 0.066 + lift_m
    floor_z = TABLE_Z + 0.066 + 0.015 + side / 2
    lifts = [ee_pose(ax, ay, z, yaw, pitch) for z in np.linspace(carry_z, floor_z, 4)]
    lifts += [ee_pose(ax, ay - dy, floor_z + 0.02, yaw, pitch) for dy in (0.03, 0.06)]
    move(ctx, arm, lifts, max_frames=LOCAL)
    frames = ctx.tool("robot.get_frame_count")["frames"]
    log.info("grasp", extra={"data": {"arm": arm, "yaw": yaw, "shift_m": shift, "close_look": near is not None,
                                      "tcp_cmd_z": tcp_grasp_z, "tcp_at_grasp": tcp, "frames": frames,
                                      "attempts": attempts}})
    out = {"arm_id": arm, "yaw_deg": yaw, "pitch_deg": pitch, "rotation": down_rotation(yaw, pitch),
           "tcp_grasp_z": tcp_grasp_z,
           "cube": cube, "shift_m": shift, "used_close_look": near is not None, "frames": frames}
    return {**out, "record": json.dumps(out)}
