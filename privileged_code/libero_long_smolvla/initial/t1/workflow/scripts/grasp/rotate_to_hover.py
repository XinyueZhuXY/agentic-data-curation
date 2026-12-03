"""Go to the hover pose above the grasp, turning the wrist the intended way.

The straight Cartesian servo interpolates orientation along the shortest
rotation, so a wrist turn near 180 deg can go either way - and the wrong way
drives the last joint into its stop (seen: joint 7 at its 2.897 rad limit,
servo stalled). ``compute_grasp`` chose the turn direction that keeps that
joint inside its travel; here the move is cut into legs of at most
``max_leg_deg`` about world z, each leg's rotation built as a downward frame at
the interpolated heading, so the servo has no choice of direction. For a
far-reach grasp (``tilted_hover``) the legs head for the tilted hover and the
last leg adds the pitch.
"""

import math
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation


class Output(TypedDict):
    legs: int


def run(ctx: NodeContext, pose: dict[str, Any], turn_deg: float, tilted_hover: dict[str, Any] | None = None,
        max_leg_deg: float = 75.0, tol_m: float = 0.03) -> Output:
    if tilted_hover:
        pose = tilted_hover
    here = ctx.tool("robot.get_ee_pose")["pose"]
    r = here["rotation"]
    m = Rotation.from_quat([r["x"], r["y"], r["z"], r["w"]]).as_matrix()
    h_now = math.degrees(math.atan2(m[1, 0], m[0, 0]))
    p0 = np.array([float(here["position"][k]) for k in "xyz"])
    p1 = np.array([float(pose["position"][k]) for k in "xyz"])
    n = max(1, int(math.ceil(abs(float(turn_deg)) / max_leg_deg)))
    for i in range(1, n):
        f = i / n
        down = Rotation.from_euler("z", h_now + f * float(turn_deg), degrees=True).as_matrix() @ np.diag([1.0, -1.0, -1.0])
        x, y, z, w = Rotation.from_matrix(down).as_quat()
        p = p0 + f * (p1 - p0)
        p[2] = max(p[2], p1[2])
        ctx.tool("robot.go_to_pose_cartesian",
                 pose={"position": {"x": float(p[0]), "y": float(p[1]), "z": float(p[2])},
                       "rotation": {"w": float(w), "x": float(x), "y": float(y), "z": float(z)}})
    try:
        ctx.tool("robot.go_to_pose_cartesian", pose=pose)
    except Exception:  # noqa: BLE001
        # a hover that stops a little short (far reach, wrist near its range)
        # is still a hover: the refine look and the descend take it from there
        got = ctx.tool("robot.get_ee_pose")["pose"]["position"]
        if float(np.linalg.norm(np.array([float(got[k]) for k in "xyz"]) - p1)) > tol_m:
            raise
    return {"legs": n}
