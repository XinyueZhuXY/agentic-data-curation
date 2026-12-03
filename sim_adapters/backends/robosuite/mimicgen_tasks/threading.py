"""Threading_D0 backend; task-specific code stops at this boundary."""

from __future__ import annotations

from typing import Any, Mapping

from sim_adapters.backends.robosuite.mimicgen import MimicGenBackend


# Names this backend mentions in the facts it reports.
NEEDLE_GEOM = "needle_obj_needle"
RING_GEOM_PREFIX = "tripod_obj_ring_"


class ThreadingBackend(MimicGenBackend):
    success_flag_description = "Threading benchmark success predicate"
    # Two free bodies and no articulation: unlike the drawer and lid tasks there is
    # no hinge or slide to report, so `summary_joints` stays empty and every fact a
    # policy needs about the scene is a rigid pose.
    summary_bodies = {"needle_pose": "needle_obj_root", "tripod_pose": "tripod_obj_root"}
    summary_joints: Mapping[str, str] = {}

    def success_digest(self, env: Any) -> Mapping[str, Any]:
        # Read the tolerance off the installed model rather than restating it, so a
        # different MimicGen revision cannot leave this description quietly wrong.
        ring_count = int(env.tripod.num_ring_geoms)
        radius = float(env.tripod.ring_size[1])
        return {
            "source": "Threading_D0._check_success",
            "predicate": "needle_through_ring, a single distance test on one step",
            "terms": {
                "needle_through_ring": (
                    f"the world position of geom {NEEDLE_GEOM!r} is within {radius:.4f} m of the "
                    f"mean position of the {ring_count} geoms {RING_GEOM_PREFIX}0 .. "
                    f"{RING_GEOM_PREFIX}{ring_count - 1}, which is the centre of the tripod ring"
                ),
            },
            "checks": {
                "ring_centre": (
                    f"mean of sim.data.geom_xpos over {RING_GEOM_PREFIX}i for i in "
                    f"[0, {ring_count}); the ring is drawn as a polygon of that many segments, "
                    "so the mean of the segments is its centre"
                ),
                "tolerance_m": radius,
                "measured_point": (
                    f"geom_xpos[{NEEDLE_GEOM!r}], the centre of the needle shaft, not its tip"
                ),
            },
            "observable_from_state": True,
            "note": (
                "There is no orientation term and no contact term: the predicate is satisfied the "
                "instant the shaft centre passes close enough to the ring centre, and it is "
                "satisfied just as well by a needle that happens to be lying across the ring as by "
                "one threaded through it. What makes the task hard is not the test but reaching "
                "it -- the ring is a thin annulus the needle has to be aimed through, and a "
                "misaimed approach collides with the ring geoms and pushes the tripod away."
            ),
        }
