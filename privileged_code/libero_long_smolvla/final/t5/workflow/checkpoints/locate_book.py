"""Auto-generated checkpoint sidecar for subgraph `locate_book`.

Do not edit. The original builder block is preserved verbatim
below so the harness can re-exec it and capture predicate
lambdas with their original closure cells.
"""

from __future__ import annotations

import math

import numpy as np

from gap.builder import Subgraph, Ref, START, END
from gap.runtime.verify import Checkpoint as _Checkpoint

# --- original builder block ---

from gap.builder import END, START, Ref, Subgraph

CLOSE_AXIS_OFFSET_DEG = 90.0
PAD_DROP_M = 0.107
GRIP_DEPTH_M = 0.025
PLACE_BOTTOM_M = 0.1
CARRY_BOTTOM_M = 0.21
COMP_OUT_M = -0.1032
COMP_RIGHT_M = -0.0026
LOOK_OFFSET_M = [-0.1, -0.1]

BOOK = "black_book_1"
CADDY = "desk_caddy_1"

# book origin -> top-face centre, in the book's own frame (briefing geometry)
_TOP = (-0.00047, -0.01215, 0.13657)


def _pos(world, name):
    return [round(float(v), 4) for v in world.body(name).position]


def _book_top(world):
    import numpy as np
    from scipy.spatial.transform import Rotation
    b = world.body(BOOK)
    w, x, y, z = [float(v) for v in b.quaternion_wxyz]
    r = Rotation.from_quat([x, y, z, w]).as_matrix()
    top = np.asarray(b.position, dtype=float) + r @ np.asarray(_TOP)
    thick = float(np.degrees(np.arctan2(r[1, 0], r[0, 0])) % 180.0)
    return [round(float(v), 4) for v in top], round(thick, 2)


def book_seen(world):
    return True


def book_diag(world):
    top, thick = _book_top(world)
    return {"book_top_center": top, "book_thickness_heading_deg": thick}


sg = Subgraph(name="locate_book", skill="perceiving-objects-by-height")
sg.add_node("observe", type="tool", tool="robot.get_observation")
sg.add_node("perceive", type="script", script="scripts/locate_book/perceive_by_height.py",
            inputs={"frame": Ref("observe.cameras.1"),
                    "min_height_m": 0.112, "max_height_m": 0.16, "max_footprint_m": 0.16, "select": "largest"})
sg.add_exit("found")
sg.add_exit("not_found")
sg.add_edge(START, "observe")
sg.add_edge("observe", "perceive")
sg.add_conditional_edges("perceive", {"found": "found", "not_found": "not_found"}, router_field="route")
sg.add_edge("found", END)
sg.add_edge("not_found", END)
sg.set_outputs(book_obb=Ref("perceive.obb"), book_height_m=Ref("perceive.height_m"))
sg.set_on_error("perception_failed")
sg.add_checkpoint("book_seen", book_seen, diagnostics=book_diag, validate=True,
                  rationale="diagnostic: ground-truth book top face beside the survey estimate")
# --- end original builder block ---

CHECKPOINTS: list[_Checkpoint] = [
    _Checkpoint(
        name=_c.name,
        subgraph=sg.name,
        predicate=_c.predicate,
        diagnostics_fn=_c.diagnostics,
        rationale=_c.rationale,
        validate=_c.validate,
        weight=_c.weight,
    )
    for _c in sg._checkpoints
]
