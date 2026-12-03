"""Straight-Z placement INTO a walled container: lift (Z) -> XY over the
container -> straight descend to inside the walls.

Adapted from the transporting-objects bundle's canonical script for a cell
without the cuRobo tool bundle: every leg is the connector's straight
Cartesian servo (``robot.go_to_pose_cartesian``), checked against
``robot.get_ee_pose`` afterwards (a leg that stops more than 3 cm short
raises). Heights are in the frame that servo and ``get_ee_pose`` share (the
hand), so the held item's underside sits ``hang_m`` below ``hand - hand_to_pad_m``.

* ``carry_z`` defaults to the rim plus ``rim_clearance_m`` plus what hangs
  under the hand, so the item crosses the walls - and the cartons standing on
  the table - with room to spare.
* Over the container the wrist camera looks straight down and the basket rim
  is re-measured from its depth (points within ``rim_band_m`` below the rim
  seen from the side); the release XY moves to the middle of that rim when
  both pairs of walls are seen, which removes the side camera's bias.
* ``place_offset`` is how far above the rim the hand stops; negative puts the
  pads inside the walls so the item drops only a few centimetres.
"""

import logging
import math
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

logger = logging.getLogger(__name__)


class Output(TypedDict):
    place_position: dict[str, float]
    refined: bool
    evidence: str


def _cartesian(ctx: NodeContext, x: float, y: float, z: float, rotation: dict) -> None:
    pose = {"position": {"x": float(x), "y": float(y), "z": float(z)}, "rotation": rotation}
    ctx.tool("robot.go_to_pose_cartesian", pose=pose)
    reached = ctx.tool("robot.get_ee_pose")["pose"]["position"]
    error = math.sqrt((float(reached["x"]) - x) ** 2 + (float(reached["y"]) - y) ** 2 + (float(reached["z"]) - z) ** 2)
    if error > 0.03:
        raise RuntimeError(
            f"transport leg did not reach its requested pose: error={error:.3f} m, requested=({x:.3f}, {y:.3f}, "
            f"{z:.3f}), reached=({reached['x']:.3f}, {reached['y']:.3f}, {reached['z']:.3f})")


def _wrist_rim(ctx: NodeContext, rim_z: float, band: float, centre: tuple[float, float], radius: float):
    obs = ctx.tool("robot.get_observation")
    cams = obs.get("cameras") or []
    if isinstance(cams, dict):
        cams = list(cams.values())
    cam = next((c for c in cams if "eye_in_hand" in (c.get("name") or "")), None)
    if cam is None:
        return None
    depth = np.asarray(cam["depth"], dtype=np.float64)
    k = np.asarray(cam["intrinsics"], dtype=np.float64)
    h, w = depth.shape
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    valid = np.isfinite(depth) & (depth > 0)
    z = depth[valid]
    pc = np.stack([(us[valid] - k[0, 2]) * z / k[0, 0], (vs[valid] - k[1, 2]) * z / k[1, 1], z], axis=-1)
    rot, pos = cam["pose"]["rotation"], cam["pose"]["position"]
    r = Rotation.from_quat([rot["x"], rot["y"], rot["z"], rot["w"]]).as_matrix()
    pts = pc @ r.T + np.array([pos["x"], pos["y"], pos["z"]])
    sel = (pts[:, 2] > rim_z - band) & (pts[:, 2] < rim_z + 0.015)
    sel &= np.linalg.norm(pts[:, :2] - np.asarray(centre), axis=1) < radius
    rim = pts[sel]
    if len(rim) < 200:
        return None
    lo = np.percentile(rim[:, :2], 1, axis=0)
    hi = np.percentile(rim[:, :2], 99, axis=0)
    return lo, hi, len(rim)


def run(
    ctx: NodeContext,
    container_obb: dict[str, Any],
    rim_z: float,
    carry_z: float = -1.0,
    place_offset: float = 0.05,
    hand_to_pad_m: float = 0.107,
    hang_m: float = 0.015,
    rim_clearance_m: float = 0.04,
    refine_with_wrist: bool = True,
    rim_band_m: float = 0.03,
    expected_size_m: float = 0.16,
    max_refine_m: float = 0.04,
    min_inside_m: float = 0.02,
    far_reach_m: float = 0.72,
    pull_to_m: float = 0.62,
) -> Output:
    c, e = container_obb["center"], container_obb["extent"]
    bx, by = float(c["x"]), float(c["y"])
    if carry_z < 0.0:
        carry_z = rim_z + rim_clearance_m + hang_m + hand_to_pad_m
    place_z = rim_z + place_offset
    pose = ctx.tool("robot.get_ee_pose")["pose"]
    cur, rotation = pose["position"], pose["rotation"]
    # carry level: a far-reach grasp arrives pitched; keep its jaw heading but
    # point the fingers straight down again for the lift and the drop
    rq = Rotation.from_quat([rotation["x"], rotation["y"], rotation["z"], rotation["w"]]).as_matrix()
    if rq[2, 2] > -0.97:
        h = math.atan2(rq[1, 0], rq[0, 0])
        lv = Rotation.from_euler("z", h).as_matrix() @ np.diag([1.0, -1.0, -1.0])
        qx, qy, qz, qw = Rotation.from_matrix(lv).as_quat()
        rotation = {"w": float(qw), "x": float(qx), "y": float(qy), "z": float(qz)}
    reach = math.hypot(float(cur["x"]), float(cur["y"]))
    if reach > far_reach_m:
        # A far-reach grasp (box at the table's front edge) cannot lift straight
        # up there: slide the box in toward the arm a few centimetres above the
        # table first, levelling the hand on the way, then lift.
        k = pull_to_m / reach
        pre = [(float(cur["x"]), float(cur["y"]), float(cur["z"]) + 0.03, pose["rotation"]),
               (float(cur["x"]) * k, float(cur["y"]) * k, float(cur["z"]) + 0.06, rotation)]
        for x_, y_, z_, rot_ in pre:
            try:
                ctx.tool("robot.go_to_pose_cartesian",
                         pose={"position": {"x": x_, "y": y_, "z": z_}, "rotation": rot_})
            except Exception as exc:  # noqa: BLE001
                logger.info("[transport] pull-in leg stopped short: %s", str(exc)[:160])
        cur = ctx.tool("robot.get_ee_pose")["pose"]["position"]
    _cartesian(ctx, float(cur["x"]), float(cur["y"]), carry_z, rotation)      # lift straight up
    _cartesian(ctx, bx, by, carry_z, rotation)                                # over the container
    refined = False
    ev = f"container centre ({bx:.3f}, {by:.3f}) from the scene camera"
    if refine_with_wrist:
        try:
            got = _wrist_rim(ctx, rim_z, rim_band_m, (bx, by), 0.5 * expected_size_m + 0.05)
        except Exception as exc:  # noqa: BLE001
            got = None
            logger.warning("[transport] wrist rim look failed: %s", exc)
        if got is not None:
            lo, hi, n = got
            size = hi - lo
            mid = 0.5 * (lo + hi)
            # Per axis: the wrist camera hangs off-centre on the hand, so it may
            # see both walls across one axis and only one wall along the other.
            # An axis whose rim span matches the basket's size is measured; the
            # other keeps the scene camera's value.
            used = []
            new_xy = [bx, by]
            for i, name in enumerate("xy"):
                if 0.85 * expected_size_m < size[i] < 1.3 * expected_size_m and abs(mid[i] - new_xy[i]) < max_refine_m:
                    new_xy[i] = float(mid[i])
                    used.append(name)
            ev += (f"; wrist rim {n} pts x {lo[0]:.3f}..{hi[0]:.3f} y {lo[1]:.3f}..{hi[1]:.3f} -> "
                   f"({new_xy[0]:.3f}, {new_xy[1]:.3f}) using {''.join(used) or 'neither axis'}")
            if used:
                bx, by = new_xy
                refined = True
                _cartesian(ctx, bx, by, carry_z, rotation)
    logger.info("[transport] " + ev, extra={"data": {"place": [bx, by, place_z], "refined": refined}})
    try:
        _cartesian(ctx, bx, by, place_z, rotation)                            # straight down into the walls
    except Exception as exc:  # noqa: BLE001
        # Stopping a little short (the item brushing a wall on the way in) is
        # still a release inside the basket once the item's underside is below
        # the rim; anything higher is a real failure.
        got = ctx.tool("robot.get_ee_pose")["pose"]["position"]
        underside = float(got["z"]) - hand_to_pad_m - hang_m
        if underside > rim_z - min_inside_m or math.hypot(float(got["x"]) - bx, float(got["y"]) - by) > 0.03:
            raise
        logger.info("[transport] descend stopped at hand z %.3f (item underside %.3f, rim %.3f): releasing there (%s)",
                    float(got["z"]), underside, rim_z, str(exc)[:200])
        place_z = float(got["z"])
    return {"place_position": {"x": bx, "y": by, "z": place_z}, "refined": refined, "evidence": ev}
