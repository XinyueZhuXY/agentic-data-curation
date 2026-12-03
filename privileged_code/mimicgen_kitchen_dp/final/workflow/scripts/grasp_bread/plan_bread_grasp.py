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
# Node: top-down grasp across the bread's short side, and the drop over the pot.
# ---------------------------------------------------------------------------
import logging
import math
from typing import TypedDict

from gap import NodeContext

_log = logging.getLogger(__name__)

BREAD_HALF_HEIGHT_M = 0.02
PAD_BELOW_TOP_M = 0.017  # pad centre this far under the bread's top face
HOVER_M = 0.08
LIFT_M = 0.10
# Bread lies as close as 0.28 m to the arm's column, where lifting straight up
# with the hand pointing down runs the elbow into its stop (joint 4) and the
# hand twists out of the grip; the lift also moves outward to this radius.
LIFT_MIN_RADIUS_M = 0.45
# The lift leaves outward first, barely clear of the table: with the wrist below the
# shoulder the elbow has fold to spare, while a diagonal climb near the column brings
# the wrist up to shoulder height there and pins joint 4.
LIFT_OUT_ABOVE_M = 0.025
# There the hand is also leaned: fingers pitched back toward the arm about the
# jaw axis put the wrist further out (same remedy as the switch push).
TILT_DEG = 30.0
TILT_FULL_BELOW_M = 0.32
TILT_NONE_ABOVE_M = 0.38
FIXED_JAW_DEG = 0.0
LONG_GRIP_MIN_TILT_DEG = 999.0  # t2: always grip across the short side (one visible mode)  # the long-side grip holds less well; only where the lean needs it
POT_RIM_ABOVE_FLOOR_M = 0.0675
DROP_CLEAR_M = 0.02  # bread bottom this far over the rim when released
CARRY_CLEAR_M = 0.06  # and this far while carried in (fast moves sag by centimetres)
CLEAR_BACK_M = 0.15


class Output(TypedDict):
    hover: dict
    grasp: dict
    lift_out: dict
    lift: dict
    over: dict
    drop: dict
    clear: dict
    target_obb: dict
    release_fraction: float
    heading_deg: float


BREAD_TOP_LW_M = (0.05, 0.03)  # the bread's top face; a look that saw less of it was cut off


def _whole(m: dict | None) -> bool:
    return bool(m) and abs(m["length"] - BREAD_TOP_LW_M[0]) < 0.008 and abs(m["width"] - BREAD_TOP_LW_M[1]) < 0.006


def run(ctx: NodeContext, bread: dict | None, pot: dict, refined: dict | None = None) -> Output:
    # the close look is preferred, but the fingers can cut the bread off at its image edge:
    # then the exterior camera's whole view is the better measurement
    b = refined if _whole(refined) else bread if _whole(bread) else (refined or bread)
    if not b:
        raise RuntimeError("no bread measurement to plan the grasp from")
    if not pot:
        raise RuntimeError("no pot measurement to drop the bread into")
    pot_center, pot_floor_z, pot_yaw_y = pot["center"], pot["floor_z"], pot["yaw_y"]
    x, y = float(b["center"]["x"]), float(b["center"]["y"])
    r = math.hypot(x, y)
    tilt = TILT_DEG * min(1.0, max(0.0, (TILT_NONE_ABOVE_M - r) / (TILT_NONE_ABOVE_M - TILT_FULL_BELOW_M)))
    radial = math.degrees(math.atan2(y, x))
    long_deg = math.degrees(b["yaw"])
    # jaws close across the short side (30 mm); a leaned hand needs its jaw axis across the
    # lean, so when the short side faces the arm it closes across the long side (50 mm) instead
    jaw_deg, across = long_deg + 90.0, "short"
    if tilt >= LONG_GRIP_MIN_TILT_DEG:
        perp_short = abs(math.sin(math.radians(long_deg + 90.0 - radial)))
        perp_long = abs(math.sin(math.radians(long_deg - radial)))
        if perp_short < 0.5 and perp_long > perp_short + 0.3:
            jaw_deg, across = long_deg, "long"
    # t5: one fixed wrist heading for every bread (jaws close along world x, the hand keeps its
    # start yaw); the 80 mm jaw spans the 58 mm bread diagonal at any yaw and squares it up on closing,
    # so the grasp no longer depends on a fine yaw estimate and a large, sign-dependent wrist turn
    jaw_deg, across = FIXED_JAW_DEG, "any"
    heading = command_heading(jaw_deg)
    rot, finger = lean_about_jaw(down_rotation(ctx, heading), jaw_deg,
                                 (-math.cos(math.radians(radial)), -math.sin(math.radians(radial))), tilt)
    top = float(b["top_z"])
    pad_z = top - PAD_BELOW_TOP_M
    back = -EE_TO_PAD * finger  # hand frame from the pad centre
    grasp_z = pad_z + back[2]
    # carry the bread with its long side along the pot's long inside (local y)
    d = heading  # t5: keep the grasp heading over the pot (no wrist turn while carrying)
    drop_heading = d
    rot_drop = down_rotation(ctx, drop_heading)
    rim = float(pot_floor_z) + POT_RIM_ABOVE_FLOOR_M
    # the bread hangs with its bottom (BREAD_HALF_HEIGHT_M * 2 - PAD_BELOW_TOP_M) under the pads
    drop_z = rim + DROP_CLEAR_M + 2.0 * BREAD_HALF_HEIGHT_M - PAD_BELOW_TOP_M + EE_TO_PAD
    lift_xy = (x, y) if r >= LIFT_MIN_RADIUS_M else (x * LIFT_MIN_RADIUS_M / r, y * LIFT_MIN_RADIUS_M / r)
    carry_z = drop_z + CARRY_CLEAR_M - DROP_CLEAR_M
    lift_pad_z = max(pad_z + LIFT_M, carry_z - EE_TO_PAD)
    out = {
        "hover": pose(x + back[0], y + back[1], grasp_z + HOVER_M, rot),
        "grasp": pose(x + back[0], y + back[1], grasp_z, rot),
        "lift_out": pose(lift_xy[0] + back[0], lift_xy[1] + back[1], grasp_z + LIFT_OUT_ABOVE_M, rot),
        "lift": pose(lift_xy[0] + back[0], lift_xy[1] + back[1], lift_pad_z + back[2], rot),
        "over": pose(float(pot_center["x"]), float(pot_center["y"]), carry_z, rot_drop),
        "drop": pose(float(pot_center["x"]), float(pot_center["y"]), drop_z, rot_drop),
        # nearer the arm than the pot's back wall: nothing there hides the pot from the exterior camera
        "clear": pose(float(pot_center["x"]) - CLEAR_BACK_M, float(pot_center["y"]), drop_z + 0.03, rot_drop),
        "target_obb": {"center": {"x": x, "y": y, "z": top - BREAD_HALF_HEIGHT_M},
                       "extent": {"x": 0.025, "y": 0.015, "z": BREAD_HALF_HEIGHT_M},
                       "orientation": {"w": math.cos(b["yaw"] / 2.0), "x": 0.0, "y": 0.0, "z": math.sin(b["yaw"] / 2.0)}},
        # open just enough to let go: wide jaws would reach into the pot walls on the regrasp
        "release_fraction": 0.85,  # t5: in-hand orientation varies; open wide
        "heading_deg": heading,
    }
    _log.info("bread grasp", extra={"data": {"bread": b["center"], "yaw_deg": round(math.degrees(b["yaw"]), 1),
                                             "heading": round(heading, 1), "drop_heading": round(drop_heading, 1),
                                             "across": across, "tilt_deg": round(tilt, 1),
                                             "grasp_z": round(grasp_z, 4), "drop_z": round(drop_z, 4),
                                             "refined": bool(refined), "used": "close" if b is refined else "coarse",
                                             "dims": [round(b["length"], 4), round(b["width"], 4)]}})
    return out
