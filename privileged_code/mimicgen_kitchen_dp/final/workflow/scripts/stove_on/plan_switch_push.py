"""Hand geometry shared by the kitchen motion scripts (robot-base frame).

The connector's ee pose is the hand frame; with the hand pointing straight
down the finger pads' centre sits EE_TO_PAD below it and the fingertips
EE_TO_TIP below it. A pose is built from a world point for the pads and a
jaw-closing heading through robot.grasp_frame, so the wrist rotation is the
hand's own and not a literal quaternion.
"""

import math
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

EE_TO_PAD = 0.101
EE_TO_TIP = 0.113
FINGER_T = 0.012  # finger thickness outside the pad face
JAW_OPEN_M = 0.08


# The arm starts with its jaws closing along world x at heading ~180 deg, the
# last wrist joint mid-travel; it turns ~1 rad per rad of heading, so headings
# in [HEADING_LO, HEADING_LO + 180) keep it well inside its stops.
# Measured: heading 90 -> joint 7 at 2.36 rad, 180 -> 0.79, 270 -> -0.74; it drifts up to
# ~0.45 rad further during long moves, so [HEADING_LO, HEADING_HI) keeps it off its stops.
HEADING_LO = 100.0
HEADING_HI = 340.0


def wrap_heading(deg: float) -> float:
    """Jaw lines repeat every 180 deg; return the representative the wrist reaches best."""
    return HEADING_LO + math.fmod(math.fmod(deg - HEADING_LO, 180.0) + 180.0, 180.0)


def heading_options(deg: float) -> list:
    """Every commanded heading inside the wrist's travel that puts the jaws on this line."""
    h = wrap_heading(deg)
    return [c for c in (h, h + 180.0) if HEADING_LO <= c < HEADING_HI]


# The jaws of this hand actually close along the axis the connector's
# robot.grasp_frame calls heading + 90 deg (seen in the wrist camera: the
# fingers part along the image axis the requested close heading put the pot
# handle on). Plans state the physical closing direction and convert here.
JAW_OFFSET_DEG = 90.0


def command_heading(close_dir_deg: float) -> float:
    """Commanded heading (in the wrist band) that makes the jaws close along close_dir_deg (mod 180)."""
    return wrap_heading(close_dir_deg + JAW_OFFSET_DEG)


def down_rotation(ctx: Any, heading_deg: float) -> dict:
    frame = ctx.tool("robot.grasp_frame", approach={"x": 0.0, "y": 0.0, "z": -1.0}, close_heading_deg=float(heading_deg))
    return dict(frame["rotation"])


def pose(x: float, y: float, z: float, rotation: dict) -> dict:
    return {"position": {"x": float(x), "y": float(y), "z": float(z)}, "rotation": dict(rotation)}


def lean_about_jaw(rot: dict, close_dir_deg: float, lean_xy: Any, tilt_deg: float) -> tuple[dict, np.ndarray]:
    """Pitch a straight-down hand about its jaw axis so the fingers lean toward lean_xy.

    The pad faces stay vertical (their normal is the jaw axis), so a box is
    still gripped across the same pair of faces; only the fingers incline.
    Returns the rotation and the finger (approach) direction in world.
    """
    base = Rotation.from_quat([rot["x"], rot["y"], rot["z"], rot["w"]])
    if abs(tilt_deg) < 1e-6:
        return dict(rot), base.apply([0.0, 0.0, 1.0])
    jaw = np.array([math.cos(math.radians(close_dir_deg)), math.sin(math.radians(close_dir_deg)), 0.0])
    m = base.as_matrix()
    axis = max((np.eye(3)[0], np.eye(3)[1]), key=lambda a: abs(float((m @ a) @ jaw)))
    lean = np.array([float(lean_xy[0]), float(lean_xy[1]), 0.0])
    best = None
    for sgn in (1.0, -1.0):
        r = base * Rotation.from_rotvec(sgn * math.radians(tilt_deg) * axis)
        finger = r.apply([0.0, 0.0, 1.0])
        score = float(finger @ lean)
        if best is None or score > best[2]:
            best = (r, finger, score)
    q = best[0].as_quat()
    return {"x": float(q[0]), "y": float(q[1]), "z": float(q[2]), "w": float(q[3])}, best[1]



# ---------------------------------------------------------------------------
# Node: poses that flip the stove switch by pushing its pad sideways.
# ---------------------------------------------------------------------------
import logging
from typing import TypedDict

import numpy as np
from gap import NodeContext

_log = logging.getLogger(__name__)

# The switch is a pad on a paddle hinged about world x over its round base:
# tilted toward -y it is off, toward +y it is on. Pushing the pad's face past
# the hinge line flips it; the leading finger does the pushing.
PUSH_TIP_ABOVE_TABLE_M = 0.07  # fingertip height while pushing: on the pad, hand clear above its top
START_CLEAR_M = 0.06  # leading finger face this far short of the hinge before the push
END_PAST_M = 0.006  # leading finger face this far past the hinge line at the end (~0.25 rad)
HOVER_M = 0.08
RETREAT_M = 0.07
PUSH_CLOSE_DIR_DEG = 90.0  # jaws part along world y: one finger leads the push
# Switches stand as close as 0.27 m to the arm's column, where a straight-down
# hand needs more elbow fold than joint 4 has. Pitching the fingers back toward
# the arm about the jaw axis puts the wrist further out; the jaws stay along y.
# Farther switches are pushed straight down: a pitched hand reaches over toward
# the stove and the pot standing on it.
TILT_DEG = 35.0
TILT_FULL_BELOW_M = 0.36  # hinge distance from the arm's column
TILT_NONE_ABOVE_M = 0.42


class Output(TypedDict):
    hover: dict
    start: dict
    end: dict
    retreat: dict
    direction: float


def run(ctx: NodeContext, hinge: dict, table_z: float, observation: dict, turn_on: bool = True) -> Output:
    direction = 1.0 if turn_on else -1.0
    arm = (observation.get("arms") or [{}])[0]
    width = float(arm.get("gripper_fraction", 1.0)) * JAW_OPEN_M
    lead = 0.5 * width + FINGER_T
    radius = float(np.hypot(hinge["x"], hinge["y"]))
    tilt = TILT_DEG * float(np.clip((TILT_NONE_ABOVE_M - radius) / (TILT_NONE_ABOVE_M - TILT_FULL_BELOW_M), 0.0, 1.0))
    rot, finger = lean_about_jaw(down_rotation(ctx, command_heading(PUSH_CLOSE_DIR_DEG)), PUSH_CLOSE_DIR_DEG,
                                 (-1.0, 0.0), tilt)
    # the hand frame sits EE_TO_TIP back from the fingertips along the finger direction
    back = -EE_TO_TIP * finger
    tip_z = float(table_z) + PUSH_TIP_ABOVE_TABLE_M
    x = float(hinge["x"]) + back[0]
    ee_z = tip_z + back[2]
    y_start = float(hinge["y"]) - direction * START_CLEAR_M - direction * lead + back[1]
    y_end = float(hinge["y"]) + direction * END_PAST_M - direction * lead + back[1]
    out = {
        "hover": pose(x, y_start, ee_z + HOVER_M, rot),
        "start": pose(x, y_start, ee_z, rot),
        "end": pose(x, y_end, ee_z, rot),
        "retreat": pose(x, y_end, ee_z + RETREAT_M, rot),
        "direction": direction,
    }
    _log.info("switch push", extra={"data": {"hinge": hinge, "turn_on": turn_on, "jaw_width_m": round(width, 4),
                                             "y_start": round(y_start, 4), "y_end": round(y_end, 4), "ee_z": round(ee_z, 4),
                                             "finger_dir": [round(float(v), 3) for v in finger], "tilt_deg": round(tilt, 1)}})
    return out
