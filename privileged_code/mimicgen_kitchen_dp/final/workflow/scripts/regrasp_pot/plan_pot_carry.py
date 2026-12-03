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
# Node: grasp one pot handle, carry the pot and set it down centred on a target.
# ---------------------------------------------------------------------------
import logging
import math
from typing import TypedDict

import numpy as np
from gap import NodeContext

_log = logging.getLogger(__name__)

HANDLE_PAD_BELOW_TOP_M = 0.012  # pad centre under the handle top (the handle is 20 mm tall)
HOVER_M = 0.07
PLACE_ABOVE_M = 0.015  # t3: set the pot down from just above the surface; the lower converges in the air, no press-until-timeout
RETREAT_M = 0.06
MAX_TURN_DEG = 95.0
MAX_HAND_RADIUS_M = 0.74  # hand distance from the arm's column the low pose still reaches
FINGER_CLEAR_M = 0.012  # finger thickness outside its pad
SWITCH_KEEP_OUT_M = 0.065  # outer finger to the switch hinge (pad and base reach ~40 mm out)
BREAD_KEEP_OUT_M = 0.028  # inner finger to the bread's centre when the bread is in the pot
POT_HANDLE_M = 0.06  # handle centre from the pot centre along its local y
NEXT_GRASP_WIDTH_M = 0.044  # jaw opening left after the bread is released


def _rot2(v: np.ndarray, deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def _yaw_quat(yaw: float) -> dict:
    return {"w": math.cos(yaw / 2.0), "x": 0.0, "y": 0.0, "z": math.sin(yaw / 2.0)}


class Output(TypedDict):
    hover: dict
    pre_turn: dict
    grasp: dict
    lift: dict
    carry: dict
    place: dict
    retreat: dict
    handle: dict
    target_obb: dict
    turn_deg: float
    dest_hand_radius_m: float


def _finger_conflict(hxy: np.ndarray, center: np.ndarray, width: float, avoid: list) -> float:
    """Metres by which either finger beside this handle intrudes on a keep-out disc."""
    out = hxy - center
    out = out / max(float(np.linalg.norm(out)), 1e-6)  # from the pot centre through the handle
    reach = 0.5 * width + FINGER_CLEAR_M
    fingers = [hxy + reach * out, hxy - reach * out]
    worst = 0.0
    for ob in avoid:
        p = np.array([ob["x"], ob["y"]])
        for f in fingers:
            worst = max(worst, float(ob["r"]) - float(np.linalg.norm(f - p)))
    return worst


def _options(center: np.ndarray, yaw_y: float, handles: list, dest: np.ndarray, width: float, avoid: list):
    """Every (handle, grasp heading, wrist turn) that sets the pot centred on dest, with its cost."""
    for hxy in handles:
        off = center - hxy  # pot centre seen from the hand
        conflict = _finger_conflict(hxy, center, width, avoid)
        src_radius = float(np.linalg.norm(hxy))
        for h0 in heading_options(math.degrees(yaw_y) + JAW_OFFSET_DEG):  # jaws across the bar: pot local y
            for turn in np.arange(-MAX_TURN_DEG, MAX_TURN_DEG + 1e-6, 5.0):
                h1 = h0 + float(turn)
                if not (HEADING_LO <= h1 < HEADING_HI):
                    continue
                hand = dest - _rot2(off, float(turn))
                radius = float(np.linalg.norm(hand))
                # reach first, then fingers clear of the switch and the bread, then a short wrist turn
                cost = (radius + 10.0 * max(0.0, radius - MAX_HAND_RADIUS_M) + 10.0 * conflict
                        + 0.0005 * abs(turn) + 0.0002 * (abs(h0 - 190.0) + abs(h1 - 190.0)) + 0.1 * src_radius)
                yield cost, {"hxy": hxy, "hand": hand, "turn": float(turn), "h0": h0, "h1": h1,
                             "radius": radius, "conflict": conflict}


def _handles(center: np.ndarray, yaw_y: float) -> list:
    ey = np.array([math.cos(yaw_y), math.sin(yaw_y)])
    return [center - POT_HANDLE_M * ey, center + POT_HANDLE_M * ey]


def run(ctx: NodeContext, pot: dict, target: dict, target_floor_z: float, carry_floor_above_m: float = 0.12,
        target_offset: list | None = None, observation: dict | None = None, bread: dict | None = None,
        switch_hinge: dict | None = None, switch_quality: float = 0.0, next_target: dict | None = None,
        next_target_offset: list | None = None, other_handle: bool = False) -> Output:
    """``next_target``: where the pot goes after this placement; the turn is then chosen so
    that the handle left for that next grasp is reachable and clear of the switch too.

    ``other_handle``: a retry after a failed grasp, which leaves the hand over the handle it
    tried; that handle is then left out and the pot is taken by the other one."""
    if not pot:
        raise RuntimeError("no pot measurement to plan the carry from")
    center = np.array([pot["center"]["x"], pot["center"]["y"]])
    dest = np.array([target["x"], target["y"]]) + np.asarray(target_offset or [0.0, 0.0], dtype=float)
    arm = ((observation or {}).get("arms") or [{}])[0]
    width = float(arm.get("gripper_fraction", 1.0)) * JAW_OPEN_M
    switch_avoid = []
    if switch_hinge and float(switch_quality or 0.0) > 0.0:
        switch_avoid.append({"x": switch_hinge["x"], "y": switch_hinge["y"], "r": SWITCH_KEEP_OUT_M})
    avoid = list(switch_avoid)
    if bread and math.hypot(bread["center"]["x"] - center[0], bread["center"]["y"] - center[1]) < 0.06:
        # bread inside the pot stands above the inner finger's tip; bread on the table stays below it
        avoid.append({"x": bread["center"]["x"], "y": bread["center"]["y"], "r": BREAD_KEEP_OUT_M})
    handles = [np.array([hd["x"], hd["y"]]) for hd in pot["handles"]]
    wrist_turn = None
    if other_handle:
        ee_pose = ctx.tool("robot.get_ee_pose", arm_id=0)["pose"]
        ee = ee_pose["position"]
        hand_xy = np.array([ee["x"], ee["y"]])
        er = ee_pose["rotation"]
        ee_rot = Rotation.from_quat([er["x"], er["y"], er["z"], er["w"]])
        seen = {}

        def wrist_turn(h0: float) -> float:
            """Degrees the hand turns from where it is to the grasp heading h0."""
            if h0 not in seen:
                q = down_rotation(ctx, h0)
                seen[h0] = math.degrees((Rotation.from_quat([q["x"], q["y"], q["z"], q["w"]]) * ee_rot.inv()).magnitude())
            return seen[h0]
        tried = min(range(len(handles)), key=lambda i: float(np.linalg.norm(handles[i] - hand_xy)))
        _log.info("retry", extra={"data": {"hand": hand_xy.tolist(), "left_out": handles[tried].tolist()}})
        handles = [h for i, h in enumerate(handles) if i != tried]
    nxt = None
    if next_target:
        nxt = np.array([next_target["x"], next_target["y"]]) + np.asarray(next_target_offset or [0.0, 0.0], dtype=float)
    best = None
    for cost, opt in _options(center, float(pot["yaw_y"]), handles, dest, width, avoid):
        follow = 0.0
        if nxt is not None:
            yaw_after = float(pot["yaw_y"]) + math.radians(opt["turn"])
            follow = min(c for c, _ in _options(dest, yaw_after, _handles(dest, yaw_after), nxt,
                                                 NEXT_GRASP_WIDTH_M, switch_avoid))
        if wrist_turn is not None:
            # turning the hand near half a revolution at the hover can wind the last wrist joint
            # the wrong way round into its stop
            follow += 0.004 * max(0.0, wrist_turn(opt["h0"]) - 90.0)
        if best is None or cost + follow < best[0]:
            best = (cost + follow, opt, follow)
    if best is None:
        raise RuntimeError("no handle and wrist turn keep the wrist inside its travel")
    _, opt, follow = best
    hxy, hand, turn, h0, h1, radius, conflict = (opt[k] for k in ("hxy", "hand", "turn", "h0", "h1", "radius",
                                                                  "conflict"))
    hd = {"x": float(hxy[0]), "y": float(hxy[1]), "z": float(pot["top_z"])}

    floor_z = float(pot["floor_z"])
    grasp_z = float(pot["top_z"]) - HANDLE_PAD_BELOW_TOP_M + EE_TO_PAD
    ee_above_floor = grasp_z - floor_z
    rot0 = down_rotation(ctx, h0)
    rot1 = down_rotation(ctx, h1)
    lift_z = max(floor_z, float(target_floor_z)) + carry_floor_above_m + ee_above_floor
    place_z = float(target_floor_z) + PLACE_ABOVE_M + ee_above_floor
    # a retry turns the hand on the spot, through the heading midway in the wrist band, so a
    # long turn cannot wind the last wrist joint the wrong way round
    pre_turn = pose(hxy[0], hxy[1], grasp_z + HOVER_M, rot0)
    if wrist_turn is not None:
        h_now = min(np.arange(HEADING_LO, HEADING_HI, 5.0), key=lambda h: wrist_turn(float(h)))
        h_mid = 0.5 * (float(h_now) + h0)
        pre_turn = pose(ee["x"], ee["y"], ee["z"], down_rotation(ctx, h_mid))
        _log.info("pre turn", extra={"data": {"heading_now": float(h_now), "heading_mid": h_mid, "heading_to": h0}})
    out = {
        "hover": pose(hxy[0], hxy[1], grasp_z + HOVER_M, rot0),
        "pre_turn": pre_turn,
        "grasp": pose(hxy[0], hxy[1], grasp_z, rot0),
        "lift": pose(hxy[0], hxy[1], lift_z, rot0),
        "carry": pose(hand[0], hand[1], max(lift_z, place_z + 0.03), rot1),
        "place": pose(hand[0], hand[1], place_z, rot1),
        "retreat": pose(hand[0], hand[1], place_z + RETREAT_M, rot1),
        "handle": hd,
        # the handle bar as a box: long along the pot's local x, thin along its local y
        "target_obb": {"center": {"x": float(hxy[0]), "y": float(hxy[1]), "z": float(pot["top_z"]) - 0.01},
                       "extent": {"x": 0.0275, "y": 0.007, "z": 0.01},
                       "orientation": _yaw_quat(float(pot["yaw_y"]) - math.pi / 2.0)},
        "turn_deg": turn,
        "dest_hand_radius_m": radius,
    }
    _log.info("pot carry", extra={"data": {"pot": pot["center"], "yaw_y_deg": round(math.degrees(pot["yaw_y"]), 1),
                                           "handle": hd, "dest": dest.tolist(), "grasp_heading": round(h0, 1),
                                           "turn_deg": turn, "hand_radius": round(radius, 3),
                                           "finger_conflict_m": round(conflict, 4), "follow_cost": round(follow, 4), "avoid": avoid, "jaw_width_m": round(width, 4), "grasp_z": round(grasp_z, 4),
                                           "lift_z": round(lift_z, 4), "place_z": round(place_z, 4)}})
    return out
