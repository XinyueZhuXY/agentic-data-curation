"""ThreePieceAssembly_D0/D1/D2 backend; task-specific code stops at this boundary."""

from __future__ import annotations

from typing import Any, Mapping

from sim_adapters.backends.robosuite.mimicgen import MimicGenBackend


# Names this backend mentions in the facts it reports.
BASE_BODY = "base_root"
PIECE_1_BODY = "piece_1_root"
PIECE_2_BODY = "piece_2_root"


class ThreePieceAssemblyBackend(MimicGenBackend):
    """Stack piece 1 into the base, then piece 2 onto piece 1.

    All three pieces are free bodies (the base too: it rests on the table and can be pushed).
    """

    success_flag_description = "ThreePieceAssembly benchmark success predicate"
    summary_bodies = {"base_pose": BASE_BODY, "piece_1_pose": PIECE_1_BODY, "piece_2_pose": PIECE_2_BODY}
    summary_joints: Mapping[str, str] = {}

    def task_flags(self, env: Any) -> Mapping[str, Any]:
        flags = dict(super().task_flags(env))
        flags["first_piece_assembled"] = bool(env._check_first_piece_is_assembled())
        return flags

    extra_flags = {
        "first_piece_assembled": "ThreePieceAssembly._check_first_piece_is_assembled (stage 1 of the native predicate)",
    }

    def success_digest(self, env: Any) -> Mapping[str, Any]:
        # Read sizes off the installed model rather than restating MimicGen constants.
        piece_2_size = float(env.piece_2_size)
        return {
            "source": "ThreePieceAssembly._check_success -> _check_second_piece_is_assembled(xy_thresh=0.02, z_thresh=0.02)",
            "predicate": "first_piece_assembled AND second_piece_assembled, evaluated on the same step",
            "terms": {
                "first_piece_assembled": (
                    f"norm(xy of body {PIECE_1_BODY!r} - xy of body {BASE_BODY!r}) < 0.02 m AND the gripper "
                    "is not grasping piece 1 (robosuite _check_grasp: both finger pads touching piece 1's "
                    "contact geoms). There is no height term for piece 1"
                ),
                "second_piece_assembled": (
                    f"norm(xy of {PIECE_1_BODY!r} - xy of {PIECE_2_BODY!r}) < 0.02 m AND "
                    f"|z of {PIECE_2_BODY!r} - (z of {BASE_BODY!r} + 4 * {piece_2_size:.3f})| < 0.02 m AND "
                    "the gripper is not grasping piece 2"
                ),
            },
            "checks": {
                "xy_tolerance_m": 0.02,
                "z_tolerance_m": 0.02,
                "piece_2_target_z": f"base_z + {4 * piece_2_size:.3f}",
                "measured_point": "body_xpos of the three *_root bodies",
                "grasp_test": "env._check_grasp(gripper, piece contact geoms): both fingers in contact",
            },
            "observable_from_state": True,
            "note": (
                "All three bodies are free; pushing the base moves the reference for both terms. The xy "
                "tolerance (2 cm) is about the size of one pattern cell, and the z term means piece 2 must "
                "actually be seated on piece 1, not resting on a rim."
            ),
        }
