"""robomimic Square (NutAssemblySquare, robosuite 1.5.1); task-specific code stops at this boundary."""

from __future__ import annotations

from typing import Any, Mapping

from sim_adapters.backends.robosuite.robomimic import RobomimicBackend

# Names this backend mentions in the facts it reports.
NUT_BODY = "SquareNut_main"
PEG_BODY = "peg1"


class SquareBackend(RobomimicBackend):
    success_flag_description = "robomimic Square (NutAssemblySquare) success predicate"
    # The nut is a free body and the peg is part of the table: no articulation to report.
    summary_bodies = {"nut_pose": NUT_BODY, "peg_pose": PEG_BODY}
    summary_joints: Mapping[str, str] = {}

    def success_digest(self, env: Any) -> Mapping[str, Any]:
        seated_z = float(env.table_offset[2]) + 0.05
        site = env.sim.model.site_id2name(env.robots[0].eef_site_id["right"])
        return {
            "source": "NutAssemblySquare._check_success (single_object_mode=2, square nut on peg1)",
            "predicate": "on_peg AND released, evaluated on the same step",
            "terms": {
                "on_peg": (
                    f"body {NUT_BODY!r} is within 0.03 m of body {PEG_BODY!r} in both x and y and its "
                    f"world z is below {seated_z:.3f}"
                ),
                "released": (
                    f"the distance from site {site!r} to body {NUT_BODY!r} is more than 0.0424 m "
                    "(robosuite writes `1 - tanh(10 * d) < 0.6`)"
                ),
            },
            "checks": {
                "lateral_tolerance_m": 0.03,
                "seated_world_z_below": seated_z,
                "min_gripper_clearance_m": 0.0424,
                "measured_point": f"body_xpos[{NUT_BODY!r}]",
            },
            "observable_from_state": True,
        }
