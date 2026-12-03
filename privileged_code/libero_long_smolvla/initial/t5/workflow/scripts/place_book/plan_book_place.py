"""Drop pose for the held book in the caddy's back compartment.

``transporting-objects``' compute-drop step for a named sub-region,
specialised to a book held by its top edge. The compartment point comes from
the perceived caddy face (a ``locating-fixture-faces`` feature); the wrist turns
so the jaws - and with them the book's thickness - lie along the face normal,
the compartment's narrow direction; the heights are the book's underside's,
which hangs ``hang_m`` below the pads:

- ``safe_height``: hand height for ``waypoint_move`` with the underside
  ``carry_bottom_m`` above the table, clear of the caddy's tallest wall;
- ``drop_pose`` / ``drop_position``: the underside ``place_bottom_m`` above the
  table, inside the compartment walls, for the straight descent and the release.

Heading choice and the jaw-axis correction are the grasp's
(``close_axis_offset_deg``, ``ref_heading_deg``).
"""

from typing import Any, TypedDict

import numpy as np
from gap import NodeContext


class Output(TypedDict):
    drop_x: float
    drop_y: float
    drop_rotation: dict[str, float]
    drop_position: dict[str, float]
    drop_pose: dict[str, Any]
    safe_height: float
    heading_deg: float


def _wrap(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def run(
    ctx: NodeContext,
    compartment: dict[str, float],
    face_normal: dict[str, float],
    table_z: float,
    hang_m: float,
    pad_drop_m: float = 0.107,
    carry_bottom_m: float = 0.21,
    place_bottom_m: float = 0.06,
    close_axis_offset_deg: float = 90.0,
    ref_heading_deg: float = 180.0,
) -> Output:
    normal_heading = float(np.degrees(np.arctan2(face_normal["y"], face_normal["x"])))
    cands = [normal_heading + close_axis_offset_deg, normal_heading + close_axis_offset_deg + 180.0]
    heading = min(cands, key=lambda h: abs(_wrap(h - ref_heading_deg))) % 360.0
    rotation = ctx.tool("robot.grasp_frame", approach={"x": 0.0, "y": 0.0, "z": -1.0},
                        close_heading_deg=heading)["rotation"]
    x, y = float(compartment["x"]), float(compartment["y"])
    base = float(table_z) + float(hang_m) + pad_drop_m
    drop = {"x": x, "y": y, "z": float(base + place_bottom_m)}
    return {"drop_x": x, "drop_y": y, "drop_rotation": dict(rotation), "drop_position": drop,
            "drop_pose": {"position": dict(drop), "rotation": dict(rotation)},
            "safe_height": float(base + carry_bottom_m), "heading_deg": float(heading)}
