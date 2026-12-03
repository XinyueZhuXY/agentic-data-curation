"""Top-down grasp across the square nut's handle (grasping-direct-ik, specialised).

The registered refine/align scripts close across the OBB's short horizontal
axis. For the square nut that axis is wrong: the OBB spans ring + handle, and
the graspable affordance is the handle bar sticking out of the ring along the
nut's local +x. So the grasp is composed from the live nut pose instead:

    handle   = nut_pos + R_nut @ [handle_offset, 0, 0]
    heading  = yaw(nut) +/- 90 deg     (jaws close across the bar)
    tcp_z    = handle_z + tcp_above_grip + grasp_dz

`tcp_above_grip` is the measured pose contract of this connector: the public
TCP sits 0.107 m above robosuite's grip site along the tool axis.

Close-axis calibration (measured, seed 5000000): on this connector the jaws
physically close along the TCP's local x, while robot.describe_gripper states
local y -- at reset the fingers are separated along world y although
grasp_frame's convention reads the hand as closing along world x, and a grasp
composed from that convention pushed the nut along its own handle axis. So
`close_axis_tcp` names the physical axis, and the heading handed to
robot.grasp_frame is corrected by however far its frame's physical close axis
lands from the heading asked for.

Of the two jaw headings (a parallel jaw is 180-deg symmetric) we keep the one
whose wrist excursion -- the turn to the grasp and the later turn that squares
the nut to the peg -- stays furthest from joint7's stops. Rotation is composed
by robot.grasp_frame so the hand's own close axis / TCP twist is respected.
"""

import logging
import math
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation, Slerp

log = logging.getLogger(__name__)


class Output(TypedDict):
    grasp_pose: dict
    align_pose: dict
    turn_pose: dict
    turn_half_pose: dict
    heading_deg: float
    nut_yaw_deg: float
    square_turn_deg: float
    diag: dict


def _quat_wxyz(q: dict) -> list[float]:
    return [float(q["x"]), float(q["y"]), float(q["z"]), float(q["w"])]


def _wrap180(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def _xyz(p: dict) -> np.ndarray:
    return np.array([float(p["x"]), float(p["y"]), float(p["z"])])


# Placement yaws that fit the square peg, with their extra cost in degrees of
# turn: handle toward the robot (180) keeps the hand at radius ~0.73 m over the
# peg; +-90 put it at ~0.80 m, where joint2/joint4 reached their stops on
# every seed that used them (17/17 over 60 seeds, none at 180); 0 (handle
# away, ~0.85 m) is out of reach.
PLACE_YAW_COST = {180.0: 0.0, 90.0: 150.0, -90.0: 200.0}
MAX_TURN_DEG = 200.0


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


def run(
    ctx: NodeContext,
    target_obb: Any = None,
    object_name: str = "SquareNut",
    handle_offset: float = 0.060,
    tcp_above_grip: float = 0.107,
    grasp_dz: float = 0.0,
    clearance: float = 0.0,
    close_axis_tcp: list | None = None,
    rest_z_min: float = -0.082,
    peg_azimuth_deg: float = 7.8,
    place_yaw_cost: dict | None = None,
    heading_deg: float | None = None,
) -> Output:
    place_yaw_cost = {float(k): float(v) for k, v in (place_yaw_cost or PLACE_YAW_COST).items()}
    nut = ctx.tool("sim.get_object_pose", object_name=object_name)["pose"]
    ee = ctx.tool("robot.get_ee_pose")["pose"]
    nut_p = _xyz(nut["position"])
    r_nut = Rotation.from_quat(_quat_wxyz(nut["rotation"]))
    x_axis = r_nut.apply([1.0, 0.0, 0.0])
    nut_yaw = math.degrees(math.atan2(x_axis[1], x_axis[0]))
    handle = nut_p + r_nut.apply([handle_offset, 0.0, 0.0])

    # Where the jaws physically close now, and how grasp_frame's heading maps to it.
    c_tcp = np.array(close_axis_tcp if close_axis_tcp is not None else [1.0, 0.0, 0.0], dtype=float)
    ref = ctx.tool("robot.grasp_frame", approach={"x": 0.0, "y": 0.0, "z": -1.0}, close_heading_deg=0.0)
    c_ref = Rotation.from_quat(_quat_wxyz(ref["rotation"])).apply(c_tcp)
    frame_offset = math.degrees(math.atan2(c_ref[1], c_ref[0]))  # physical heading of grasp_frame(0)
    r_ee = Rotation.from_quat(_quat_wxyz(ee["rotation"]))
    c_now = r_ee.apply(c_tcp)
    heading_now = math.degrees(math.atan2(c_now[1], c_now[0]))

    # Plan the whole wrist excursion: the turn to the grasp, then the turn that
    # squares the nut on the peg (placement yaw chosen by _plan_place, which the
    # carry subgraph re-runs from live state).
    joints = ctx.tool("robot.get_joint_state").get("joints", [])
    q7 = next((j for j in joints if j["name"].endswith("joint7")), None)
    q7_pos = float(q7["position"]) if q7 else 0.0
    q7_lim = (float(q7["limit"]["lower"]), float(q7["limit"]["upper"])) if q7 else (-2.9, 2.9)
    ee_p = _xyz(ee["position"])
    az_now = math.degrees(math.atan2(ee_p[1], ee_p[0]))
    az_nut = math.degrees(math.atan2(handle[1], handle[0]))
    best = None
    bases = (nut_yaw + 90.0, nut_yaw - 90.0)
    if heading_deg is not None:
        # Heading already planned (and turned to) upstream: keep that jaw side.
        bases = (min(bases, key=lambda b: abs(_wrap180(b - float(heading_deg)))),)
    for base in bases:
        d_grasp = _wrap180(base - heading_now)
        q7_g = q7_pos - math.radians(d_grasp) + math.radians(az_nut - az_now)
        score = abs(d_grasp) + _room_penalty(q7_g, q7_lim)
        place = _plan_place(nut_yaw, q7_g, az_nut, peg_azimuth_deg, q7_lim, place_yaw_cost)
        score += place[1]
        if best is None or score < best[0]:
            best = (score, heading_now + d_grasp, d_grasp, place[0], place[2])
    heading = best[1]

    frame = ctx.tool(
        "robot.grasp_frame", approach={"x": 0.0, "y": 0.0, "z": -1.0},
        close_heading_deg=_wrap180(heading - frame_offset),
    )
    rot = dict(frame["rotation"])
    # A nut still bouncing from its spawn drop reads low; it rests at rest_z_min.
    grasp_z = max(float(nut_p[2]), rest_z_min) + tcp_above_grip + grasp_dz
    if clearance <= 0.0:
        clearance = float(ctx.tool("robot.describe_workspace")["align_clearance_m"])
    grasp_pose = {
        "position": {"x": float(handle[0]), "y": float(handle[1]), "z": grasp_z},
        "rotation": rot,
    }
    align_pose = {
        "position": {"x": float(handle[0]), "y": float(handle[1]), "z": grasp_z + clearance},
        "rotation": rot,
    }
    # The same rotation reached in place, in two shortest-path halves: a large
    # wrist turn blended with the transit starves the translation (measured
    # stalls at 63 and 108 deg, seeds 5000008 / 5000010).
    r_goal = Rotation.from_quat(_quat_wxyz(rot))
    r_half = Slerp([0.0, 1.0], Rotation.concatenate([r_ee, r_goal]))([0.5])[0]
    here = {k: float(ee["position"][k]) for k in "xyz"}
    hx, hy, hz, hw = r_half.as_quat()
    turn_half_pose = {"position": dict(here), "rotation": {"w": float(hw), "x": float(hx), "y": float(hy), "z": float(hz)}}
    turn_pose = {"position": dict(here), "rotation": rot}
    diag = {
        "nut_pos": nut_p.round(4).tolist(),
        "handle": handle.round(4).tolist(),
        "heading_now": round(heading_now, 2),
        "turn_to_grasp": round(best[2], 2),
        "place_yaw": best[3],
        "place_turn": round(best[4], 2),
        "q7": None if q7 is None else round(float(q7["position"]), 3),
        "frame_offset": round(frame_offset, 2),
        "ee_pos": _xyz(ee["position"]).round(4).tolist(),
    }
    log.info("handle_grasp", extra={"data": diag})
    return {
        "grasp_pose": grasp_pose,
        "align_pose": align_pose,
        "turn_pose": turn_pose,
        "turn_half_pose": turn_half_pose,
        "heading_deg": float(heading),
        "nut_yaw_deg": float(nut_yaw),
        "square_turn_deg": float(best[4]),
        "diag": diag,
    }
