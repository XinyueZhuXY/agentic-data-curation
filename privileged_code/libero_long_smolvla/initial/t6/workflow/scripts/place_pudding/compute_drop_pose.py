"""Drop pose that puts the held object's centre at a perceived spot.

transporting-objects' compute_drop, for placing ONTO a surface: the target is
the perceived anchor's centre (the plate) plus an optional table-frame offset
(the region beside it), optionally clamped into a table-frame band
(``clamp_x`` / ``clamp_y``: the benchmark's "right of the plate" region is a
fixed patch of the table, not a patch that moves with the plate, so a pure
plate-relative offset would leave it for plates near the ends of their reset
range), the held object's own centre is what lands there
(``held_offset`` = grasp point minus object centre, measured at grasp time),
and the height comes from the live wrist height measured right after the
close: the object's base was at ``held_base_z`` when the jaws closed, so the
TCP-to-base distance is ``ee_z - held_base_z`` and the drop TCP height puts the
base ``release_gap`` above ``support_z`` (the anchor's top when unset). The
wrist keeps the rotation it grasped with, so nothing unspools in transit.
"""

from typing import Any, TypedDict

from gap import NodeContext
from gap_core.types import OrientedBoundingBox, Se3Pose, Vec3


class Output(TypedDict):
    drop_pose: Se3Pose
    above_pose: Se3Pose
    target: Vec3
    tcp_to_base_m: float


def run(
    ctx: NodeContext,
    anchor_obb: OrientedBoundingBox,
    held_base_z: float,
    held_offset: Vec3 | None = None,
    offset_x: float = 0.0,
    offset_y: float = 0.0,
    support_z: float | None = None,
    release_gap: float = 0.006,
    carry_clearance: float = 0.04,
    clamp_x: list | None = None,
    clamp_y: list | None = None,
) -> Output:
    live = ctx.tool("robot.get_ee_pose")["pose"]
    ee_z = float(live["position"]["z"])
    tcp_to_base = ee_z - float(held_base_z)
    c = anchor_obb["center"]
    if support_z is None:
        support_z = float(c["z"]) + float(anchor_obb["extent"]["z"])
    tx = float(c["x"]) + float(offset_x)
    ty = float(c["y"]) + float(offset_y)
    if clamp_x:
        tx = min(max(tx, float(clamp_x[0])), float(clamp_x[1]))
    if clamp_y:
        ty = min(max(ty, float(clamp_y[0])), float(clamp_y[1]))
    off: dict[str, Any] = held_offset or {"x": 0.0, "y": 0.0}
    px = tx + float(off["x"])
    py = ty + float(off["y"])
    z = float(support_z) + float(release_gap) + tcp_to_base
    rot = dict(live["rotation"])
    drop: Se3Pose = {"position": {"x": px, "y": py, "z": z}, "rotation": rot}
    above: Se3Pose = {"position": {"x": px, "y": py, "z": z + float(carry_clearance)}, "rotation": rot}
    return {"drop_pose": drop, "above_pose": above,
            "target": {"x": tx, "y": ty, "z": float(support_z)}, "tcp_to_base_m": tcp_to_base}
