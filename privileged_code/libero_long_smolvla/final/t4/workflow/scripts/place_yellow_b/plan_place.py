"""Plan the put-down of a mug held by its rim so the cup's centre lands on the plate's centre.

The hand keeps the rotation it grasped with, so the cup hangs at a fixed offset from the
TCP: the grasp-time offset (perceived cup centre minus grasp TCP, XY) and the grasp-time
height of the TCP above the cup's base. The release TCP puts the cup's base
``release_clearance_m`` above the plate's perceived floor (the cup's base height below the
TCP comes from the post-lift look, ``measure_held``); the carry pose is straight above it.
"""

from typing import TypedDict

from gap import NodeContext
from gap_core.types import OrientedBoundingBox, Se3Pose, Vec3


class Output(TypedDict):
    carry_pose: Se3Pose
    release_pose: Se3Pose
    retreat_pose: Se3Pose
    evidence: str


def run(
    ctx: NodeContext,
    plate_obb: OrientedBoundingBox,
    mug_center: Vec3,
    tcp_above_base_m: float,
    grasp_pose: Se3Pose,
    release_clearance_m: float = 0.012,
    carry_z: float = 0.0,
    retreat_m: float = 0.10,
    offset_x_m: float = 0.0,
    offset_y_m: float = 0.0,
) -> Output:
    pc = plate_obb["center"]
    plate_top = float(pc["z"]) + float(plate_obb["extent"]["z"])
    plate_bottom = float(pc["z"]) - float(plate_obb["extent"]["z"])
    gp = grasp_pose["position"]
    dx = float(gp["x"]) - float(mug_center["x"])
    dy = float(gp["y"]) - float(mug_center["y"])
    tcp_above_base = float(tcp_above_base_m)
    tx = float(pc["x"]) + dx + offset_x_m
    ty = float(pc["y"]) + dy + offset_y_m
    # the cup's base is let go just above the plate's floor
    release_z = plate_bottom + release_clearance_m + tcp_above_base
    here = ctx.tool("robot.get_ee_pose")["pose"]
    rot = dict(here["rotation"])
    cz = max(carry_z, release_z + 0.05, float(here["position"]["z"]))
    carry = {"position": {"x": tx, "y": ty, "z": cz}, "rotation": rot}
    release = {"position": {"x": tx, "y": ty, "z": release_z}, "rotation": rot}
    retreat = {"position": {"x": tx, "y": ty, "z": release_z + retreat_m}, "rotation": rot}
    return {
        "carry_pose": carry,
        "release_pose": release,
        "retreat_pose": retreat,
        "evidence": (f"plate ({float(pc['x']):.3f},{float(pc['y']):.3f}) top {plate_top:.3f}; TCP offset "
                     f"({dx:.3f},{dy:.3f}), {tcp_above_base:.3f} above the cup base; release z {release_z:.3f}"),
    }
