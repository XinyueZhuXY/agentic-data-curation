"""Square_D0 backend; task-specific code stops at this boundary."""

from __future__ import annotations

from typing import Any, Mapping

from sim_adapters.backends.robosuite.mimicgen import MimicGenBackend


# Names this backend mentions in the facts it reports.
NUT_BODY = "SquareNut_main"
PEG_BODY = "peg1"
GRIP_SITE = "gripper0_grip_site"


class SquareBackend(MimicGenBackend):
    success_flag_description = "Square (NutAssemblySquare) benchmark success predicate"
    # The square nut is a free body and the peg is welded to the table, so there is
    # no articulation to report and `summary_joints` stays empty.
    summary_bodies = {"nut_pose": NUT_BODY, "peg_pose": PEG_BODY}
    summary_joints: Mapping[str, str] = {}

    def success_digest(self, env: Any) -> Mapping[str, Any]:
        # Read the seating height off the installed model rather than restating it.
        # `on_peg` compares against table_offset[2] + 0.05, and the table height is
        # the one number here that a robosuite revision could move.
        seated_z = float(env.table_offset[2]) + 0.05
        return {
            "source": "NutAssemblySquare._check_success with single_object_mode=2",
            "predicate": "on_peg AND released, evaluated on the same step",
            "terms": {
                "on_peg": (
                    f"body {NUT_BODY!r} is within 0.03 m of body {PEG_BODY!r} in both x and y "
                    f"and its world z is below {seated_z:.3f}; the peg stands 0.10 m proud of "
                    "the table, so the height term means the nut has actually slid down it "
                    "rather than being held above it"
                ),
                "released": (
                    f"the distance from site {GRIP_SITE!r} to body {NUT_BODY!r} is more than "
                    "0.0424 m. robosuite writes this as `1 - tanh(10 * d) < 0.6`, which is the "
                    "same inequality. It is measured to the centre of the nut's ring, not to "
                    "the handle the fingers hold, and those are about 0.054 m apart, so a hand "
                    "gripping the handle normally already clears it while still holding on"
                ),
            },
            "checks": {
                "lateral_tolerance_m": 0.03,
                "seated_world_z_below": seated_z,
                "min_gripper_clearance_m": 0.0424,
                "measured_point": (
                    f"body_xpos[{NUT_BODY!r}], which is the centre of the nut's square ring, "
                    "not the handle the gripper holds"
                ),
            },
            "observable_from_state": True,
            "note": (
                "Both terms must hold on the same control step. A hand still holding the nut "
                "close to the ring fails the clearance term, so success lands on the frame the "
                "nut finishes sliding down with the hand already clear. There is no "
                "orientation term -- the nut's square hole is 0.06 m across and the peg 0.032 m, "
                "so a badly turned nut fouls the peg on the way down rather than failing a test."
            ),
        }
