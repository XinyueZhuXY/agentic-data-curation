"""Top-down grasp pose on a moka pot's lid knob, closing along world x.

The pose comes from the perceived knob alone. The hand's own geometry fixes how
far its lowest finger point hangs below the reported end-effector
(``finger_drop_m``); the knob stands ``knob_protrusion_m`` above the lid. The
fingers are aimed to stop ``lid_clearance_m`` above the lid so the pads close on
the knob, not on the lid. Closing along x keeps the open fingers clear of the
handle, which leaves the pot towards -y.

Also returns a small box around the knob for ``compute_align_pose``.
"""

from typing import Any, TypedDict

import numpy as np
from gap import NodeContext


class Output(TypedDict):
    grasp_pose: dict[str, Any]
    knob_obb: dict[str, Any]


def run(
    ctx: NodeContext,
    knob: dict[str, float],
    close_heading_deg: float = 0.0,
    finger_drop_m: float = 0.118,
    knob_protrusion_m: float = 0.0188,
    lid_clearance_m: float = 0.001,
) -> Output:
    # A parallel jaw is symmetric: of the two headings that close along the same line, take the one
    # nearer the wrist's current yaw so the pre-rotation is small.
    current = ctx.tool("robot.get_ee_pose")["pose"]["rotation"]
    cur = np.array([current[k] for k in ("w", "x", "y", "z")])
    options = [ctx.tool("robot.grasp_frame", close_heading_deg=float(close_heading_deg))["rotation"],
               ctx.tool("robot.grasp_frame", close_heading_deg=float(close_heading_deg) + 180.0)["rotation"]]
    rotation = max(options, key=lambda q: abs(float(np.dot(cur, [q[k] for k in ("w", "x", "y", "z")]))))
    z = float(knob["z"]) - knob_protrusion_m + lid_clearance_m + finger_drop_m
    grasp = {"position": {"x": float(knob["x"]), "y": float(knob["y"]), "z": z}, "rotation": rotation}
    obb = {"center": {"x": float(knob["x"]), "y": float(knob["y"]), "z": float(knob["z"]) - 0.5 * knob_protrusion_m},
           "extent": {"x": 0.006, "y": 0.006, "z": 0.5 * knob_protrusion_m},
           "orientation": {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0}}
    return {"grasp_pose": grasp, "knob_obb": obb}
