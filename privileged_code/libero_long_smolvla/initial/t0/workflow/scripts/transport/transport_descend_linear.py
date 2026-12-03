"""Straight-Z placement of a held can into one slot of the basket.

``transporting-objects``' canonical ``transport_descend_linear`` adapted to a
connector with no cuRobo (no ``curobo.plan_directed_linear`` /
``curobo.plan_to_pose``): lift straight up at
the grasp XY, cross level to above the slot, then a straight vertical descent
to the release height. The wrist keeps the rotation it grasped with. Every leg
is a ``robot.go_to_pose_cartesian`` line checked against ``robot.get_ee_pose``
afterwards (a leg that stops more than ``leg_tolerance_m`` short raises).

Heights are measured from the perceived table, in the hand frame the
connector reports (the pads sit ~0.105 m below it):

* ``carry_height_m`` - the hand height for the crossing; with the pads 45 mm
  above the can bottom this keeps the can's underside clear of the basket rim
  (perceived ~0.15 m above the table) by a few centimetres;
* ``release_height_m`` - the hand height at release: low enough that the can
  falls only a few centimetres onto the basket floor, high enough that the
  hand stays above the rim.

``turn_deg`` turns the hand about the vertical during the crossing (the can
is a cylinder, so only the jaws turn): a can grasped with the jaws across y
enters the basket with them across x, where the slot keeps the fingers clear
of the end walls.

The slot is the perceived basket centre plus ``slot_dx``/``slot_dy`` - two
cans stand side by side along x, each well inside the basket's contain region.
"""

import logging
import math
from typing import TypedDict

import numpy as np
from gap import NodeContext
from gap_core.types import OrientedBoundingBox, Vec3
from scipy.spatial.transform import Rotation

logger = logging.getLogger(__name__)


class Output(TypedDict):
    place_position: Vec3


def _line(ctx: NodeContext, x: float, y: float, z: float, rotation: dict, tol: float,
          name: str, tries: int = 2, max_steps: int = 0) -> tuple[dict, float, str]:
    """One straight leg; a stall or a miss gets another try. Returns (reached, error, stall message).

    With ``max_steps`` the leg is a step-bounded ``robot.go_to_pose`` instead: a
    descent that meets the liner or the other can gives up after that many
    control steps rather than creeping against it for the servo's full 200.
    """
    pose = {"position": {"x": float(x), "y": float(y), "z": float(z)}, "rotation": rotation}
    stall = ""
    for _ in range(tries):
        try:
            if max_steps > 0:
                ctx.tool("robot.go_to_pose", pose=pose, max_steps=int(max_steps), tolerance=float(tol))
            else:
                ctx.tool("robot.go_to_pose_cartesian", pose=pose)
            stall = ""
        except Exception as exc:  # noqa: BLE001 - a stalled servo still reports where it stopped
            stall = str(exc)[:160]
        reached = ctx.tool("robot.get_ee_pose")["pose"]["position"]
        error = math.dist((reached["x"], reached["y"], reached["z"]), (x, y, z))
        if error <= tol:
            break
    logger.info("leg %s", name, extra={"data": {"target": [x, y, z], "reached": [reached["x"], reached["y"],
                                                 reached["z"]], "error_m": error, "stall": stall}})
    return reached, error, stall


def _turned(ctx: NodeContext, rotation: dict, turn_deg: float) -> dict:
    """The hand rotation turned ``turn_deg`` about the world vertical, toward the
    middle of the last wrist joint's travel (the sign is chosen from its reading)."""
    if abs(turn_deg) < 1e-6:
        return rotation
    joints = ctx.tool("robot.get_joint_state")["joints"]
    wrist = joints[-1]
    # A turn about world +z is a turn about the downward tool axis the other way.
    sign = 1.0 if float(wrist["position"]) > 0.5 * (wrist["limit"]["lower"] + wrist["limit"]["upper"]) else -1.0
    r = Rotation.from_euler("z", sign * abs(turn_deg), degrees=True) * Rotation.from_quat(
        [rotation["x"], rotation["y"], rotation["z"], rotation["w"]])
    q = r.as_quat()
    return {"x": float(q[0]), "y": float(q[1]), "z": float(q[2]), "w": float(q[3])}


def _require(reached: dict, error: float, stall: str, tol: float, name: str) -> None:
    if error > tol:
        raise RuntimeError(
            f"transport leg {name} did not reach its pose: error={error:.3f} m, reached=({reached['x']:.3f}, "
            f"{reached['y']:.3f}, {reached['z']:.3f}) {stall}")


def run(
    ctx: NodeContext,
    container_obb: OrientedBoundingBox,
    table_z: float,
    slot_dx: float = 0.0,
    slot_dy: float = 0.0,
    carry_height_m: float = 0.34,
    release_height_m: float = 0.24,
    inside_height_m: float = 0.29,
    leg_tolerance_m: float = 0.006,
    lateral_tolerance_m: float = 0.012,
    turn_deg: float = 0.0,
    descend_max_steps: int = 40,
) -> Output:
    c = container_obb["center"]
    bx, by = float(c["x"]) + slot_dx, float(c["y"]) + slot_dy
    pose = ctx.tool("robot.get_ee_pose")["pose"]
    cur, rotation = pose["position"], pose["rotation"]
    carry_z = float(table_z) + carry_height_m
    release_z = float(table_z) + release_height_m
    r, e, st = _line(ctx, cur["x"], cur["y"], carry_z, rotation, leg_tolerance_m, "lift")
    _require(r, e, st, 0.03, "lift")
    rotation = _turned(ctx, rotation, turn_deg)
    r, e, st = _line(ctx, bx, by, carry_z, rotation, leg_tolerance_m, "cross")
    _require(r, e, st, lateral_tolerance_m, "cross")
    r, e, st = _line(ctx, bx, by, release_z, rotation, leg_tolerance_m, "descend", tries=1,
                     max_steps=descend_max_steps)
    # A descent that stops on a wall or the other can with the hand below
    # ``inside_height_m`` has the can's underside below the rim - inside the
    # walls; release there. Stopping higher means the can is on the rim.
    if e > leg_tolerance_m and float(r["z"]) > float(table_z) + inside_height_m:
        _require(r, e, st, leg_tolerance_m, "descend")
    bx, by, release_z = float(r["x"]), float(r["y"]), float(r["z"])
    logger.info("over slot", extra={"data": {"slot": [bx, by, release_z]}})
    return {"place_position": {"x": bx, "y": by, "z": release_z}}
