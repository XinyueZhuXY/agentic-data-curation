"""Plan a low pinch-carry that slides the scissors along their long axis toward the fixture.

The later stand-up turns the scissors about their blade tip; with the tip where
the reset left it the hand would have to finish too close to the arm's base. The
blade-tip target is set from the perceived hook: ``standoff_m`` short of the
shank tip along the handle direction. The pinch is across the handles at the
pivot (jaw line through the centre of mass), carried only ``carry_height_m``
off the bench, so a slip merely sets the scissors down nearby; the scissors are
re-perceived afterwards in any case.
"""
import logging
import math
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext

log = logging.getLogger(__name__)


class Output(TypedDict):
    grasp_pose: dict[str, Any]
    hover_pose: dict[str, Any]
    shift_m: float
    shift_dir: dict[str, float]


def run(ctx: NodeContext, grasp_point: dict, handle_dir: dict, tip_point: dict, table_z: float, shaft_tip: dict,
        standoff_m: float = 0.16, grasp_height_m: float = 0.0165, hover_m: float = 0.08,
        max_shift_m: float = 0.20) -> Output:
    h = np.array([handle_dir["x"], handle_dir["y"], 0.0]); h /= np.linalg.norm(h)
    close = np.cross(h, np.array([0.0, 0.0, -1.0]))
    heading = math.degrees(math.atan2(close[1], close[0]))
    frame = ctx.tool("robot.grasp_frame", approach={"x": 0.0, "y": 0.0, "z": -1.0}, close_heading_deg=heading)
    rot = dict(frame["rotation"])
    p = np.array([grasp_point["x"], grasp_point["y"], float(table_z) + grasp_height_m])
    tip = np.array([tip_point["x"], tip_point["y"]])
    want_tip = float(shaft_tip["x"]) - standoff_m  # along world x toward the board
    shift = float(np.clip((want_tip - tip[0]) / max(h[0], 0.2), 0.0, max_shift_m))
    pose = lambda dz: {"position": {"x": float(p[0]), "y": float(p[1]), "z": float(p[2] + dz)}, "rotation": rot}  # noqa: E731
    log.info("shift", extra={"data": {"shift_m": shift, "tip": tip.tolist(), "want_tip_x": want_tip}})
    return {"grasp_pose": pose(0.0), "hover_pose": pose(hover_m), "shift_m": shift,
            "shift_dir": {"x": float(h[0]), "y": float(h[1]), "z": 0.0}}
