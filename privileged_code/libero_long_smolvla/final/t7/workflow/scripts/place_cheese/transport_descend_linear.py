"""Carry the held object over a walled container and lower it to just above the rim.

transporting-objects' walled-container path (``transport_descend_linear``)
without the cuRobo legs, which are not deployed here: every leg is the
connector's straight Cartesian servo, checked against ``robot.get_ee_pose``.

1. lift straight up to the carry height (skipped when already there);
2. straight line over the drop point at the carry height, keeping the wrist
   rotation the grasp arrived with;
3. straight down until the object's underside is ``rim_clearance_m`` above the
   rim - negative lowers it inside the walls, so it is let go a few
   centimetres above the floor (or the item already there) instead of
   being dropped from over the rim; the jaws must then close across the
   container's wider interior, which the grasp heading takes care of.

The drop point is the container centre plus ``offset_xy`` (world metres). The
held object hangs ``hang_m`` below the fingertip centre (measured at the grasp
as fingertip height above the table); the fingertip centre is ``tcp_offset_m``
below the commanded hand pose.
"""

import logging
import math
from typing import TypedDict

from gap import NodeContext

logger = logging.getLogger(__name__)


class Output(TypedDict):
    place_position: dict
    release_z: float


def _leg(ctx: NodeContext, x: float, y: float, z: float, rotation: dict, tol: float = 0.03) -> None:
    pose = {"position": {"x": float(x), "y": float(y), "z": float(z)}, "rotation": rotation}
    try:
        ctx.tool("robot.go_to_pose_cartesian", pose=pose)
    except Exception as exc:  # noqa: BLE001
        logger.info("transport leg stalled", extra={"data": {"error": str(exc)[:300]}})
    r = ctx.tool("robot.get_ee_pose")["pose"]["position"]
    err = math.sqrt((r["x"] - x) ** 2 + (r["y"] - y) ** 2 + (r["z"] - z) ** 2)
    if err > tol:
        raise RuntimeError(f"transport leg stopped {err:.3f} m short: requested ({x:.3f}, {y:.3f}, {z:.3f}), "
                           f"reached ({r['x']:.3f}, {r['y']:.3f}, {r['z']:.3f})")


def run(
    ctx: NodeContext,
    container_obb: dict,
    ee_pose_at_grasp: dict,
    surface_z: float = 0.0,
    offset_xy: list | None = None,
    rim_clearance_m: float = 0.02,
    carry_clearance_m: float = 0.04,
    tcp_offset_m: float = 0.107,
) -> Output:
    offset_xy = offset_xy or [0.0, 0.0]
    c, e = container_obb["center"], container_obb["extent"]
    rim_z = float(c["z"]) + float(e["z"])
    tx, ty = float(c["x"]) + float(offset_xy[0]), float(c["y"]) + float(offset_xy[1])
    hang = max(0.0, float(ee_pose_at_grasp["position"]["z"]) - tcp_offset_m - float(surface_z))
    release_z = rim_z + rim_clearance_m + hang + tcp_offset_m
    # The lateral leg clears the rim with the object's underside, whatever the
    # release height (a release inside the walls is below the rim).
    carry_z = max(release_z, rim_z + carry_clearance_m + hang + tcp_offset_m)
    now = ctx.tool("robot.get_ee_pose")["pose"]
    rot = now["rotation"]
    p = now["position"]
    if float(p["z"]) < carry_z - 0.01:
        _leg(ctx, p["x"], p["y"], carry_z, rot)
    _leg(ctx, tx, ty, carry_z, rot)
    _leg(ctx, tx, ty, release_z, rot, tol=0.02)
    logger.info("transport", extra={"data": {"rim_z": rim_z, "hang": hang, "release_z": release_z,
                                              "target": [tx, ty]}})
    return {"place_position": {"x": tx, "y": ty, "z": release_z}, "release_z": float(release_z)}
