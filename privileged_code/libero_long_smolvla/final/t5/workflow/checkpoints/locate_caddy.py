"""Auto-generated checkpoint sidecar for subgraph `locate_caddy`.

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


def caddy_seen(world):
    return True


def caddy_diag(world):
    return {"caddy_pos": _pos(world, CADDY)}


sg = Subgraph(name="locate_caddy", skill="locating-fixture-faces")
sg.add_node("observe", type="tool", tool="robot.get_observation")
sg.add_node("segment", type="script", script="scripts/locate_caddy/segment_caddy.py",
            inputs={"cameras": Ref("observe.cameras"), "camera_name": "agentview"})
sg.add_node("face", type="script", script="scripts/locate_caddy/locate_fixture_face.py",
            inputs={"frame": Ref("segment.frame"), "work_volume": Ref("segment.work_volume"),
                    "facing": [1.0, 0.0, 0.0], "width_range_m": [0.36, 0.46],
                    "features": {"back_compartment": {"right": COMP_RIGHT_M, "out": COMP_OUT_M, "up": 0.0}}})
sg.add_exit("found")
sg.add_exit("not_found")
sg.add_edge(START, "observe")
sg.add_edge("observe", "segment")
sg.add_conditional_edges("segment", {"found": "face", "not_found": "not_found"}, router_field="route")
sg.add_conditional_edges("face", {"found": "found", "not_found": "not_found"}, router_field="route")
sg.add_edge("found", END)
sg.add_edge("not_found", END)
sg.set_outputs(compartment=Ref("face.features.back_compartment"), face_normal=Ref("face.face_normal"),
               table_z=Ref("segment.table_z"))
sg.set_on_error("perception_failed")
sg.add_checkpoint("caddy_seen", caddy_seen, diagnostics=caddy_diag, validate=True,
                  rationale="diagnostic: ground-truth caddy pose beside the perceived face")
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
