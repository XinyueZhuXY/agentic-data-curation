"""CoffeePreparation_D0 backend; task-specific code stops at this boundary."""

from __future__ import annotations

from typing import Any, Mapping

from sim_adapters.backends.robosuite.mimicgen import MimicGenBackend


# Names this backend mentions in the facts it reports.
LID_JOINT = "coffee_machine_lid_main_joint0"
DRAWER_JOINT = "CabinetObject_goal_slidey"
BASE_PLATE_GEOM = "coffee_machine_base_g0"
POD_BODY = "coffee_pod_main"
POD_HOLDER_BODY = "coffee_machine_pod_holder_root"
LID_BODY = "coffee_machine_lid_main"
MUG_BODY = "mug_main"


class CoffeePreparationBackend(MimicGenBackend):
    """The longest task here, and the only one decided by a millimetre.

    Everything the predicate asks for is a function of the current scene, so unlike
    the Kitchen this adapter reports no extra flags. What it does report is how
    small the pod's target is: the horizontal tolerance is the difference of two
    radii, 5.2 mm, and it is not visible anywhere in the geometry table as a single
    number.
    """

    success_flag_description = "CoffeePreparation benchmark success predicate"
    summary_bodies = {
        "mug_pose": MUG_BODY,
        "pod_pose": POD_BODY,
        "pod_holder_pose": POD_HOLDER_BODY,
    }
    summary_joints = {"lid_qpos": LID_JOINT, "drawer_qpos": DRAWER_JOINT}

    def success_digest(self, env: Any) -> Mapping[str, Any]:
        # Read the installed model rather than copying constants from MimicGen source.
        # The structured checks go to briefing.json; the exact inequalities below go
        # to briefing.md so an agent can author benchmark-faithful checkpoints.
        holder = [float(value) for value in env.pod_holder_size]
        pod = [float(value) for value in env.pod_size]
        lid = [float(value) for value in env.coffee_machine.lid_size]
        radial_tolerance = holder[0] - pod[0]
        return {
            "source": "CoffeePreparation._check_success",
            "checks": {
                "lid_closed": {"joint": LID_JOINT, "operator": "<",
                               "threshold_rad": 15.0 * 3.141592653589793 / 180.0},
                "pod_horizontal": {"norm_xy_max_m": radial_tolerance,
                                   "holder_radius_m": holder[0], "pod_radius_m": pod[0]},
                "pod_vertical": {"pod_half_height_m": pod[2],
                                 "holder_half_height_m": holder[2],
                                 "lid_half_height_m": lid[2],
                                 "lower": "pod_z - pod_half_height >= holder_z - holder_half_height",
                                 "upper": "pod_z + pod_half_height <= lid_z - lid_half_height"},
            },
            "predicate": "lid_closed AND pod_in_holder AND mug_on_machine, "
                         "evaluated on the same step",
            "terms": {
                "lid_closed": (
                    f"state['joints'][{LID_JOINT!r}] < 0.2618 rad (15 degrees). The hinge "
                    "opens to about 2.1 rad, so this is the only one of the three terms "
                    "with room to spare"
                ),
                "pod_in_holder": (
                    f"body {POD_BODY!r} must sit inside body {POD_HOLDER_BODY!r} on both "
                    "axes. Exact horizontal check: norm(pod_xy - holder_xy) <= "
                    f"{radial_tolerance:.4f} m = {holder[0]:.4f} - {pod[0]:.4f}. "
                    "Exact lower check: "
                    f"pod_z - {pod[2]:.4f} >= holder_z - {holder[2]:.4f}. "
                    "Exact upper check: "
                    f"pod_z + {pod[2]:.4f} <= lid_z - {lid[2]:.4f}. "
                    "These are body-centre inequalities using measured model half-extents, "
                    "not an approximate containment predicate"
                ),
                "mug_on_machine": (
                    f"the z axis of body {MUG_BODY!r} is within a cosine distance of 1e-3 "
                    f"of world +z, and some mug geom touches {BASE_PLATE_GEOM!r}. Upright "
                    "and resting on the base plate; hovering over it does not count"
                ),
            },
            "observable_from_state": True,
            "note": (
                "Three things must be true at once at the end, but they are won at three "
                "different times and the middle of the episode can undo the first. The mug "
                "is seated before the lid is ever opened, and it stays there while the arm "
                "opens the drawer, fetches the pod and reaches back over the machine -- a "
                "knock that tips the mug off upright costs the episode with no other symptom. "
                "The lid must be open to insert the pod and closed to succeed, so it has to "
                "be put back at the end."
            ),
        }
