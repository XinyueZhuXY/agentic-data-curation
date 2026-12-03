"""Close a swung-open hinged door by sweeping the closed fingertips around its hinge.

The door's hinge comes from the camera-measured fixture frame and its open
angle from the camera's view of the door's top edge. The fingertips (jaws
closed, hand pointing straight down) are lowered on the outer side of the
door, a safe angle beyond where the door was seen, at ``radius_m`` from the
hinge and ``standoff_m`` outside the door plane, with the hand itself above
the door's top edge. They then follow the circle around the hinge in small
angular steps, pushing the door ahead of them, past the closed angle by
``overshoot_rad`` so the door is pressed shut against its frame.

Each step is a blocking ``robot.go_to_pose``; a step the servo cannot finish
(the door resisting) is accepted and the sweep goes on from where the hand
actually is.
"""

import logging
import math
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)


class Output(TypedDict):
    start_angle: float
    end_angle: float
    steps: int
    stalls: int
    final_tcp: dict


def _vec(v: Any) -> np.ndarray:
    if isinstance(v, dict):
        return np.array([v["x"], v["y"], v["z"]], dtype=np.float64)
    return np.asarray(v, dtype=np.float64).reshape(3)


def _quat(m: np.ndarray) -> dict[str, float]:
    x, y, z, w = Rotation.from_matrix(m).as_quat()
    return {"w": float(w), "x": float(x), "y": float(y), "z": float(z)}


def run(
    ctx: NodeContext,
    hinge: dict,
    door_angle: float,
    push_tcp_z: float,
    approach_tcp_z: float,
    radius_m: float = 0.165,
    standoff_m: float = 0.045,
    behind_rad: float = 0.40,
    most_open_rad: float = -2.40,
    overshoot_rad: float = 0.10,
    step_rad: float = 0.14,
    step_max_steps: int = 5,
    free_step_rad: float = 0.35,
    free_max_steps: int = 5,
    contact_margin_rad: float = 0.12,
    final_max_steps: int = 15,
    tcp_offset_m: float = 0.107,
) -> Output:
    h = _vec(hinge)
    theta = float(door_angle)
    if not math.isfinite(theta):
        theta = most_open_rad + behind_rad          # door not seen: start beyond the most open door
    start = max(theta - behind_rad, most_open_rad)

    ee = ctx.tool("robot.get_ee_pose")["pose"]
    q = ee["rotation"]
    cur = Rotation.from_quat([q["x"], q["y"], q["z"], q["w"]]).as_matrix()
    # straight down, jaw axis kept as close as possible to its current heading
    a = np.array([0.0, 0.0, -1.0])
    t = cur[:, 0] - (cur[:, 0] @ a) * a
    if np.linalg.norm(t) < 1e-3:
        t = np.array([1.0, 0.0, 0.0])
    t /= np.linalg.norm(t)
    rot = _quat(np.column_stack([t, np.cross(a, t), a]))

    def pusher(psi: float, z: float) -> np.ndarray:
        u = np.array([math.cos(psi), math.sin(psi), 0.0])
        n_out = np.array([math.sin(psi), -math.cos(psi), 0.0])
        p = h + radius_m * u + standoff_m * n_out
        p[2] = z
        return p

    def go(tcp: np.ndarray, max_steps: int = 0) -> bool:
        pose = {"position": dict(zip("xyz", map(float, tcp - tcp_offset_m * a))), "rotation": rot}
        try:
            ctx.tool("robot.go_to_pose", pose=pose, max_steps=int(max_steps))
            return True
        except Exception as exc:  # noqa: BLE001 - the door resisting a step is expected
            log.info("sweep step stalled", extra={"data": {"error": str(exc)[:200]}})
            return False

    go(pusher(start, approach_tcp_z))            # above the door's outer side
    go(pusher(start, push_tcp_z))                # fingertips down beside it
    ctx.tool("robot.close_gripper", settle_steps=2)
    stalls = 0
    n = 0
    # free arc up to just short of where the door was seen: long strides
    free_end = min(theta - contact_margin_rad, overshoot_rad) if math.isfinite(float(door_angle)) else start
    psi = start
    while psi < free_end - 1e-9:
        psi = min(psi + free_step_rad, free_end)
        n += 1
        go(pusher(psi, push_tcp_z), free_max_steps)
    # pushing arc: short strides, the controller keeps leaning on the door
    end = overshoot_rad
    while psi < end - 1e-9:
        psi = min(psi + step_rad, end)
        n += 1
        if not go(pusher(psi, push_tcp_z), step_max_steps if psi < end else final_max_steps):
            stalls += 1
    got = ctx.tool("robot.get_ee_pose")["pose"]["position"]
    log.info("sweep", extra={"data": {"start": round(start, 3), "door_seen": round(theta, 3), "steps": n, "stalls": stalls}})
    return {"start_angle": start, "end_angle": end, "steps": n, "stalls": stalls, "final_tcp": got}
