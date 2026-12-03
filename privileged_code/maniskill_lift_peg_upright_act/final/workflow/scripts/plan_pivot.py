"""Hand path that stands the end-gripped peg up by pivoting it on its other end.

The peg is held lightly near its far end and its near end rests on the table.
Moving the grip point on a circle about the near end's lower edge (radius the
grip point's distance from that edge) turns the peg about the jaw axis inside
the fingers while the hand keeps its orientation; at a quarter turn the peg
stands on the near end with the grip point straight above it. Waypoints are
spaced in angle; the last is the standing pose (turned overshoot_deg past the
quarter turn, because the peg lags the hand inside the light grip), optionally a little lower so the
end is pressed onto the table before the release. hang_pose is the standing pose
raised by hang_m: lifted clear of the table, the lightly held peg swings about
the jaw axis to hang plumb below the grip.
"""

import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext

log = logging.getLogger(__name__)


class Output(TypedDict):
    waypoints: list
    hang_pose: dict[str, Any]
    stand_pose: dict[str, Any]
    pivot: dict[str, float]


def run(
    ctx: NodeContext,
    far_end: dict[str, float],
    peg_axis: dict[str, float],
    length_m: float = 0.24,
    width_m: float = 0.05,
    grip_in_m: float = 0.03,
    tip_z_m: float = 0.006,
    tip_drop_m: float = 0.113,
    pad_half_m: float = 0.01,
    angles_deg: Any = (30.0, 60.0, 90.0),
    overshoot_deg: float = 0.0,
    final_drop_m: float = 0.0,
    radius_scale: float = 1.0,
    hang_m: float = 0.03,
) -> Output:
    ee = ctx.tool("robot.get_ee_pose")["pose"]
    rot = dict(ee["rotation"])
    axis = np.array([peg_axis["x"], peg_axis["y"], 0.0])
    axis /= np.linalg.norm(axis)
    far = np.array([far_end["x"], far_end["y"], 0.0])
    pivot = far - length_m * axis                      # lower edge of the near end
    u0 = (length_m - grip_in_m) * radius_scale          # grip point along the peg from the pivot
    v0 = tip_z_m + pad_half_m                           # and above the table (middle of the finger pads)
    hand_above_grip = tip_drop_m - pad_half_m           # reported hand pose above the grip point
    gy = float(ee["position"]["y"])
    wps = []
    for a in list(angles_deg):
        th = np.radians(float(a) if float(a) < 90.0 else float(a) + overshoot_deg)
        u = u0 * np.cos(th) - v0 * np.sin(th)
        v = u0 * np.sin(th) + v0 * np.cos(th)
        p = pivot + u * axis
        wps.append({"position": {"x": float(p[0]), "y": gy, "z": float(v + hand_above_grip)}, "rotation": rot})
    last = dict(wps[-1]["position"])
    last["z"] = float(last["z"] - final_drop_m)
    stand = {"position": last, "rotation": rot}
    hang = {"position": dict(last), "rotation": rot}
    hang["position"]["z"] = float(last["z"] + hang_m)
    log.info("pivot", extra={"data": {"pivot": pivot.tolist(), "radius": float(np.hypot(u0, v0)),
                                      "stand": [last["x"], last["y"], last["z"]]}})
    return {"waypoints": wps, "hang_pose": hang, "stand_pose": stand, "pivot": {"x": float(pivot[0]), "y": float(pivot[1]), "z": 0.0}}
