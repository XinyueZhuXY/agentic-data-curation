"""MugCleanup_D1 backend; task-specific code stops at this boundary."""

from __future__ import annotations

from typing import Any, Mapping

from sim_adapters.backends.robosuite.mimicgen import MimicGenBackend


# Names this backend mentions in the facts it reports.
DRAWER_JOINT = "DrawerObject_goal_slidey"
DRAWER_FLOOR_GEOM = "DrawerObject_drawer_bottom"
MUG_BODY = "cleanup_object_main"


class MugCleanupBackend(MimicGenBackend):
    success_flag_description = "MugCleanup benchmark success predicate"
    summary_bodies = {"mug_pose": MUG_BODY, "drawer_pose": "DrawerObject_main"}
    summary_joints = {"drawer_qpos": DRAWER_JOINT}

    def success_digest(self, env: Any) -> Mapping[str, Any]:
        return {
            "source": "MugCleanup_D1._check_success",
            "predicate": "object_in_drawer AND object_upright AND drawer_closed, "
                         "evaluated on the same step",
            "terms": {
                "object_in_drawer": (
                    f"any mug geom is in contact with geom {DRAWER_FLOOR_GEOM!r}; resting on "
                    "the drawer floor counts, hovering or leaning on a side wall does not"
                ),
                "object_upright": (
                    f"the z axis of body {MUG_BODY!r} is within a cosine distance of 1e-3 of "
                    "world +z, i.e. the dot product exceeds 0.999. This is roughly 2.6 degrees "
                    "of tilt and is the term the hammer task does not have: a mug that lands "
                    "in the drawer on its side is in the drawer and has still failed"
                ),
                "drawer_closed": (
                    f"state['joints'][{DRAWER_JOINT!r}] > -0.01; the slide is 0 when shut and "
                    "negative when open, so the drawer must be pushed back almost flush"
                ),
            },
            "observable_from_state": True,
            "note": (
                "All three terms must hold on the same control step. Uprightness is the "
                "tightest of the three and is decided by how the mug is released, not by how "
                "it was carried: a mug set down off-level rocks and settles, and whether it "
                "settles inside 0.999 decides the episode."
            ),
        }
