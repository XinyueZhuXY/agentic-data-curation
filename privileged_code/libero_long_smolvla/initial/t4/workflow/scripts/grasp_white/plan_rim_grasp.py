"""Plan a top-down grasp on one wall of a mug's rim from its perceived rim circle.

The jaws straddle the wall: the TCP sits on the rim circle on the side ``side_heading_deg``
points to (world XY, from the mug centre), the closing axis runs radially, so one finger
goes inside the cup and the other outside. Gravity then pulls the cup's centre along the
closing axis and puts no twist on the grip. The hand keeps its current top-down rotation (no wrist
turn); the wall is chosen where its closing line is radial, on the side nearer
``side_heading_deg``. The hover pose is
straight above the grasp at the same rotation (grasping-direct-ik's align-then-descend);
the lift pose is straight above it again.
"""

from typing import TypedDict

import numpy as np
from gap import NodeContext
from gap_core.types import OrientedBoundingBox, Se3Pose, Vec3
from scipy.spatial.transform import Rotation


class Output(TypedDict):
    grasp_pose: Se3Pose
    hover_pose: Se3Pose
    lift_pose: Se3Pose
    mug_center: Vec3
    mug_bottom_z: float
    evidence: str


def _quat(q: dict) -> np.ndarray:
    return np.array([q["x"], q["y"], q["z"], q["w"]], dtype=np.float64)


def run(
    ctx: NodeContext,
    mug_obb: OrientedBoundingBox,
    side_heading_deg: float = 180.0,
    grip_depth_m: float = 0.03,
    wall_inset_m: float = 0.0,
    hover_m: float = 0.10,
    lift_m: float = 0.10,
) -> Output:
    c = mug_obb["center"]
    r = float(mug_obb["extent"]["x"])
    top = float(c["z"]) + float(mug_obb["extent"]["z"])
    bottom = float(c["z"]) - float(mug_obb["extent"]["z"])
    pose = ctx.tool("robot.get_ee_pose")["pose"]
    rot = Rotation.from_quat(_quat(pose["rotation"]))
    # the jaws close along the hand's tool-x axis (seen at home: world y); keep the rotation the
    # hand has, and put the TCP on the rim where that closing line is radial, on the wall
    # nearer ``side_heading_deg``.
    close = rot.apply([1.0, 0.0, 0.0])[:2]
    close /= np.linalg.norm(close)
    want = np.array([np.cos(np.radians(side_heading_deg)), np.sin(np.radians(side_heading_deg))])
    u = close if close @ want >= 0 else -close
    gx = float(c["x"]) + (r - wall_inset_m) * u[0]
    gy = float(c["y"]) + (r - wall_inset_m) * u[1]
    # commanded / reported poses are the hand frame; the pads sit |tcp_offset| further along
    # the approach axis (robot.describe_arm), so the hand target is the pad target backed off
    off = ctx.tool("robot.describe_arm").get("tcp_offset") or {}
    reach = float(np.linalg.norm([off.get("x", 0.0), off.get("y", 0.0), off.get("z", 0.0)]))
    approach = rot.apply([0.0, 0.0, 1.0])
    pad = np.array([gx, gy, top - grip_depth_m])
    gx, gy, gz = (pad - reach * approach).tolist()
    rotation = {k: float(pose["rotation"][k]) for k in ("w", "x", "y", "z")}
    best_ang = float(np.degrees(np.arccos(np.clip(abs(close @ want), -1.0, 1.0))))
    grasp = {"position": {"x": gx, "y": gy, "z": gz}, "rotation": rotation}
    hover = {"position": {"x": gx, "y": gy, "z": gz + hover_m}, "rotation": rotation}
    lift = {"position": {"x": gx, "y": gy, "z": gz + lift_m}, "rotation": rotation}
    return {
        "grasp_pose": grasp,
        "hover_pose": hover,
        "lift_pose": lift,
        "mug_center": {"x": float(c["x"]), "y": float(c["y"]), "z": top},
        "mug_bottom_z": bottom,
        "evidence": (f"rim r={r * 1000:.0f} mm top={top * 1000:.0f} mm; pads at {np.round(pad, 3).tolist()}, "
                     f"hand at ({gx:.3f},{gy:.3f},{gz:.3f}), "
                     f"wall {best_ang:.0f} deg off the preferred side"),
    }
