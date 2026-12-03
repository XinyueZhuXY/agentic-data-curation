"""Turn the held nut about the vertical so its square hole is square to the peg.

The peg is a square box aligned with the world axes and the nut's ring is
90-deg symmetric, so any nut yaw that is a multiple of 90 deg fits. Which one
is a reach question, not a fit question: the hand holds the handle ~6 cm out
from the hole, so with the handle pointing away from the robot (yaw 0) the
hand would have to sit at ~0.85 m radius over the peg, past the elbow's stop
(measured: joint4 pinned, seed 5000000), and at yaw +-90 (~0.80 m)
joint2/joint4 reached their stops on 17/17 seeds that used it. `place_yaw_cost` ranks the fitting yaws;
joint7's room is checked with the same wrist model the grasp used.

The turn is applied to the hand as a world-z rotation at its current position
(orient first, translate after -- placing-held-feature's rule), and is also
returned halved so a large turn runs as two shortest-path legs.

Also reports the nut's tilt and whether it is still lifted with the hand, so a
dropped nut is routed rather than carried.
"""

import logging
import math
from typing import TypedDict

from gap import NodeContext
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)

PLACE_YAW_COST = {180.0: 0.0, 90.0: 150.0, -90.0: 200.0}
MAX_TURN_DEG = 200.0


class Output(TypedDict):
    route: str
    pose: dict
    pose_half: dict
    yaw_error_deg: float
    place_yaw_deg: float
    tilt_deg: float
    nut_z: float


def _q(d: dict) -> list[float]:
    return [float(d["x"]), float(d["y"]), float(d["z"]), float(d["w"])]


def _wrap180(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def _room_penalty(q7: float, lim: tuple, margin: float = 0.35) -> float:
    room = min(q7 - lim[0], lim[1] - q7)
    return 1000.0 * (margin - room) if room < margin else 0.0


def _plan_place(nut_yaw: float, q7_now: float, az_now: float, az_peg: float, lim: tuple,
                costs: dict) -> tuple:
    """(placement yaw, cost, turn) for squaring the held nut on the peg.

    A down-pointing hand yawed by +d (deg) moves joint7 by about -d, plus the
    change in the hand's azimuth about the base (joint1 carries the rest).
    Both turn directions are considered: the turn runs as two half legs, each
    under 180 deg, so the servo follows the chosen direction.
    """
    best = None
    for target, extra in costs.items():
        short = _wrap180(float(target) - nut_yaw)
        for d in (short, short - 360.0 if short > 0 else short + 360.0):
            if abs(d) > MAX_TURN_DEG:
                continue
            q7 = q7_now - math.radians(d) + math.radians(az_peg - az_now)
            cost = abs(d) + float(extra) + _room_penalty(q7, lim)
            if best is None or cost < best[1]:
                best = (float(target), cost, d)
    return best


def _turned(ee: dict, deg: float) -> dict:
    r = Rotation.from_euler("z", deg, degrees=True) * Rotation.from_quat(_q(ee["rotation"]))
    qx, qy, qz, qw = r.as_quat()
    return {"position": dict(ee["position"]),
            "rotation": {"w": float(qw), "x": float(qx), "y": float(qy), "z": float(qz)}}


def run(
    ctx: NodeContext,
    object_name: str = "SquareNut",
    tol_deg: float = 2.0,
    min_nut_z: float = -0.06,
    peg_azimuth_deg: float = 7.8,
    place_yaw_cost: dict | None = None,
) -> Output:
    costs = {float(k): float(v) for k, v in (place_yaw_cost or PLACE_YAW_COST).items()}
    nut = ctx.tool("sim.get_object_pose", object_name=object_name)["pose"]
    ee = ctx.tool("robot.get_ee_pose")["pose"]
    joints = ctx.tool("robot.get_joint_state").get("joints", [])
    q7 = next((j for j in joints if j["name"].endswith("joint7")), None)
    q7_pos = float(q7["position"]) if q7 else 0.0
    q7_lim = (float(q7["limit"]["lower"]), float(q7["limit"]["upper"])) if q7 else (-2.9, 2.9)
    r_nut = Rotation.from_quat(_q(nut["rotation"]))
    x_axis = r_nut.apply([1.0, 0.0, 0.0])
    z_axis = r_nut.apply([0.0, 0.0, 1.0])
    yaw = math.degrees(math.atan2(x_axis[1], x_axis[0]))
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(z_axis[2])))))
    nut_z = float(nut["position"]["z"])
    az_now = math.degrees(math.atan2(float(ee["position"]["y"]), float(ee["position"]["x"])))
    target, _, turn = _plan_place(yaw, q7_pos, az_now, peg_azimuth_deg, q7_lim, costs)
    if nut_z < min_nut_z:
        route = "dropped"
    elif abs(turn) <= tol_deg:
        route = "square"
    else:
        route = "turn"
    data = {"yaw": round(yaw, 2), "place_yaw": target, "turn": round(turn, 2), "tilt": round(tilt, 2),
            "nut_z": round(nut_z, 4), "q7": round(q7_pos, 3), "route": route}
    log.info("square", extra={"data": data})
    return {"route": route, "pose": _turned(ee, turn), "pose_half": _turned(ee, 0.5 * turn),
            "yaw_error_deg": turn, "place_yaw_deg": target, "tilt_deg": tilt, "nut_z": nut_z}
