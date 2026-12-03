"""HammerCleanup_D1 backend; task-specific code stops at this boundary."""

from __future__ import annotations

from typing import Any, Mapping

from sim_adapters.backends.robosuite.mimicgen import MimicGenBackend


# Names this backend mentions in the facts it reports.
DRAWER_JOINT = "CabinetObject_goal_slidey"
DRAWER_FLOOR_GEOM = "CabinetObject_drawer_bottom"


class HammerCleanupBackend(MimicGenBackend):
    success_flag_description = "HammerCleanup benchmark success predicate"
    summary_bodies = {"hammer_pose": "hammer_root", "cabinet_pose": "CabinetObject_main"}
    summary_joints = {"drawer_qpos": DRAWER_JOINT}

    def success_digest(self, env: Any) -> Mapping[str, Any]:
        return {
            "source": "HammerCleanup_D1._check_success",
            "predicate": "object_in_drawer AND cabinet_closed, evaluated on the same step",
            "terms": {
                "object_in_drawer": (
                    f"any hammer geom is in contact with geom {DRAWER_FLOOR_GEOM!r}; resting on "
                    "the tray floor counts, hovering or leaning on a side wall does not"
                ),
                "cabinet_closed": (
                    f"state['joints'][{DRAWER_JOINT!r}] > -0.01; the slide is 0 when shut and "
                    "negative when open, so the drawer must be pushed back almost flush"
                ),
            },
            "observable_from_state": True,
            "note": (
                "Both terms must hold on the same control step. A hammer that lands in the tray "
                "and a drawer that closes are each necessary and neither is sufficient."
            ),
        }
