"""Turn the gripped knob: rotate the hand about the vertical through the grip point.

The jaws hold the lever at the knob's pivot, so a pure wrist yaw about the
vertical turns the knob about its own axis. The turn is streamed in
``n_steps`` equal increments (each a Cartesian move holding the grip point),
positive = counter-clockwise seen from above, the direction that leaves the
knob's off stop. Returns the yaw the hand actually reached; whether the stove
actually came on is judged afterwards from the camera (check_stove_on), so a
short turn is only raised when ``min_turn_deg`` asks for it.
"""

import logging
from typing import TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)


class Output(TypedDict):
    turned_deg: float
    final_pose: dict
    retreat_pose: dict


def _q(r):
    return [r["x"], r["y"], r["z"], r["w"]]


def run(ctx: NodeContext, grip_pose: dict, turn_deg: float = 75.0, n_steps: int = 3,
        retreat_m: float = 0.08, min_turn_deg: float = 0.0) -> Output:
    r0 = Rotation.from_quat(_q(grip_pose["rotation"]))
    stalls = []
    for i in range(1, n_steps + 1):
        # hold wherever the knob lets the hand sit; only the yaw is commanded to change
        pos = dict(ctx.tool("robot.get_ee_pose")["pose"]["position"])
        r = Rotation.from_rotvec([0.0, 0.0, np.radians(turn_deg) * i / n_steps]) * r0
        x, y, z, w = r.as_quat()
        try:
            ctx.tool("robot.go_to_pose_cartesian",
                     pose={"position": pos, "rotation": {"x": float(x), "y": float(y), "z": float(z), "w": float(w)}})
        except Exception as exc:  # the knob holds the grip point: a servo stall here is a position residual
            stalls.append(f"step {i}: {str(exc)[:160]}")
    got = ctx.tool("robot.get_ee_pose")["pose"]
    rel = Rotation.from_quat(_q(got["rotation"])) * r0.inv()
    turned = float(np.degrees(rel.as_rotvec()[2]))
    log.info("twist", extra={"data": {"turned_deg": turned, "stalls": stalls}})
    if turned < min_turn_deg:
        raise RuntimeError(f"knob twist reached only {turned:.1f} deg of {turn_deg:.0f} (need {min_turn_deg:.0f}); "
                           + "; ".join(stalls))
    up = {"position": {"x": float(got["position"]["x"]), "y": float(got["position"]["y"]),
                       "z": float(got["position"]["z"]) + retreat_m}, "rotation": dict(got["rotation"])}
    return {"turned_deg": turned, "final_pose": got, "retreat_pose": up}
