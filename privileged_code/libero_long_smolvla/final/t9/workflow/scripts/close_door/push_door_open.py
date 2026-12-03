"""Swing a nearly-shut hinged door wider open, out of the carry path.

A door left open only ~75 degrees stands beside the cavity entrance, where
the long hand and the wrist would brush it while carrying the mug in. The
closed fingertips are lowered on the door's inner (closing) side - above the
mug, below the door's top edge, with the hand itself above that edge - and
swept around the camera-measured hinge in the opening direction until the
door is at ``open_to_rad``. Doors already open wider than ``skip_below_rad``
are left alone. The hand then returns to the pose it started from. The returned ``door_angle`` is where the door now stands
(the estimate the push implies), for the closing sweep to start behind it.
"""

import logging
import math
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)


class Output(TypedDict):
    door_angle: float
    pushed: bool
    steps: int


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
    retreat_tcp_z: float,
    open_to_rad: float = -1.95,
    skip_below_rad: float = -9.0,  # v2: always widen (one mode in every scene; was -1.80)
    radius_m: float = 0.20,
    inset_m: float = 0.03,
    lead_rad: float = 0.08,
    start_gap_rad: float = 0.06,
    step_rad: float = 0.15,
    step_max_steps: int = 5,
    tcp_offset_m: float = 0.107,
) -> Output:
    theta = float(door_angle)
    if not math.isfinite(theta) or theta <= skip_below_rad:
        return {"door_angle": theta, "pushed": False, "steps": 0}
    h = _vec(hinge)
    ee = ctx.tool("robot.get_ee_pose")["pose"]
    q = ee["rotation"]
    cur = Rotation.from_quat([q["x"], q["y"], q["z"], q["w"]]).as_matrix()
    a = np.array([0.0, 0.0, -1.0])
    t = cur[:, 0] - (cur[:, 0] @ a) * a
    t /= np.linalg.norm(t)
    rot = _quat(np.column_stack([t, np.cross(a, t), a]))

    def pusher(psi: float, z: float) -> np.ndarray:
        u = np.array([math.cos(psi), math.sin(psi), 0.0])
        n_in = np.array([-math.sin(psi), math.cos(psi), 0.0])
        p = h + radius_m * u + inset_m * n_in
        p[2] = z
        return p

    def go(tcp: np.ndarray, max_steps: int = 0) -> None:
        pose = {"position": dict(zip("xyz", map(float, tcp - tcp_offset_m * a))), "rotation": rot}
        try:
            ctx.tool("robot.go_to_pose", pose=pose, max_steps=int(max_steps))
        except Exception as exc:  # noqa: BLE001 - the door resisting a step is expected
            log.info("open step stalled", extra={"data": {"error": str(exc)[:200]}})

    psi = theta + start_gap_rad
    go(pusher(psi, approach_tcp_z))
    ctx.tool("robot.close_gripper", settle_steps=2)
    go(pusher(psi, push_tcp_z))
    end = open_to_rad - lead_rad
    n = 0
    while psi > end + 1e-9:
        psi = max(psi - step_rad, end)
        n += 1
        go(pusher(psi, push_tcp_z), step_max_steps if psi > end else 0)
    go(pusher(psi, retreat_tcp_z), 0)
    # back to the pose the arm started from, so the next phase begins from the
    # same wrist configuration it would have had without this push
    try:
        ctx.tool("robot.go_to_pose", pose=ee)
    except Exception as exc:  # noqa: BLE001
        log.info("return stalled", extra={"data": {"error": str(exc)[:200]}})
    log.info("door widened", extra={"data": {"seen": round(theta, 3), "to": open_to_rad, "strides": n}})
    return {"door_angle": float(open_to_rad), "pushed": True, "steps": n}
