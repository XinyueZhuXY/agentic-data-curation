"""Coffee_D0/D1/D2 backend; task-specific code stops at this boundary."""

from __future__ import annotations

from typing import Any, Mapping

from sim_adapters.backends.robosuite.mimicgen import MimicGenBackend


# Names this adapter mentions in the facts it reports.
LID_JOINT = "coffee_machine_lid_main_joint0"
POD_BODY = "coffee_pod_main"
POD_HOLDER_BODY = "coffee_machine_pod_holder_root"
LID_BODY = "coffee_machine_lid_main"


class CoffeeBackend(MimicGenBackend):
    """Pod into the holder, lid shut: CoffeePreparation's last stage on its own.

    The lid starts open (2*pi/3 rad), so the task is a millimetre insertion followed by
    a hinge swing that must not lift the pod back out.
    """

    success_flag_description = "Coffee benchmark success predicate"
    summary_bodies = {"pod_pose": POD_BODY, "pod_holder_pose": POD_HOLDER_BODY}
    summary_joints = {"lid_qpos": LID_JOINT}

    def success_digest(self, env: Any) -> Mapping[str, Any]:
        # Read the installed model rather than copying constants from MimicGen source.
        holder = [float(value) for value in env.pod_holder_size]
        pod = [float(value) for value in env.pod_size]
        lid = [float(value) for value in env.coffee_machine.lid_size]
        radial_tolerance = holder[0] - pod[0]
        return {
            "source": "Coffee._check_success",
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
            "predicate": "lid_closed AND pod_in_holder, evaluated on the same step",
            "terms": {
                "lid_closed": (
                    f"state['joints'][{LID_JOINT!r}] < 0.2618 rad (15 degrees). The lid starts "
                    "open at about 2.09 rad"
                ),
                "pod_in_holder": (
                    f"body {POD_BODY!r} must sit inside body {POD_HOLDER_BODY!r} on both "
                    "axes. Exact horizontal check: norm(pod_xy - holder_xy) <= "
                    f"{radial_tolerance:.4f} m = {holder[0]:.4f} - {pod[0]:.4f}. "
                    f"Exact lower check: pod_z - {pod[2]:.4f} >= holder_z - {holder[2]:.4f}. "
                    f"Exact upper check: pod_z + {pod[2]:.4f} <= lid_z - {lid[2]:.4f}. "
                    "These are body-centre inequalities using measured model half-extents"
                ),
            },
            "observable_from_state": True,
        }
