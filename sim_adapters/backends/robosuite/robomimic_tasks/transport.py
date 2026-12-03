"""robomimic Transport (TwoArmTransport, two Panda arms, robosuite 1.5.1); task-specific code stops here.

Two robots, robot0 and robot1, one OSC_POSE arm each: the action is 14 numbers, robot0's 7 then robot1's 7. GaP's
robot.* tools take `arm_id` (0 = robot0, 1 = robot1); poses of both arms and of every object are in robot0's base
frame (the connector frame).
"""

from __future__ import annotations

from typing import Any, Mapping

from sim_adapters.backends.robosuite.robomimic import RobomimicBackend


class TransportBackend(RobomimicBackend):
    success_flag_description = "robomimic Transport (TwoArmTransport) success predicate"
    summary_bodies = {"payload_pose": "payload_root", "trash_pose": "trash_main",
                      "start_bin_pose": "transport_start_bin_root", "target_bin_pose": "transport_target_bin_root",
                      "trash_bin_pose": "transport_trash_bin_root", "lid_pose": "transport_start_bin_lid_root"}
    summary_joints: Mapping[str, str] = {}

    def action_spec(self) -> Mapping[str, Any]:
        arm = ["dx", "dy", "dz", "dax", "day", "daz", "gripper"]
        return {"controller": "normalized OSC_POSE, two arms", "shape": [14], "range": [-1.0, 1.0],
                "components": [f"robot0_{c}" for c in arm] + [f"robot1_{c}" for c in arm],
                "strict_validation": True}

    def success_digest(self, env: Any) -> Mapping[str, Any]:
        return {
            "source": ("TwoArmTransport._check_success = transport.payload_in_target_bin and "
                       "transport.trash_in_trash_bin"),
            "terms": {
                "payload_in_target_bin": "the payload (body 'payload_root') is inside the target bin",
                "trash_in_trash_bin": "the trash (body 'trash_main') is inside the trash bin",
            },
            "observable_from_state": True,
            "note": ("Thresholds are in robosuite's models/tasks (TransportGroup) and "
                     "environments/manipulation/two_arm_transport.py (installed version 1.5.1)."),
        }

    def graph_runtime_digest(self, env: Any) -> Mapping[str, Any]:
        digest = dict(super().graph_runtime_digest(env))
        digest["pose_contract"] = list(digest.get("pose_contract") or []) + [
            "Two arms: robot.* motion, gripper and pose tools take arm_id (0 = robot0, 1 = robot1; default 0).",
            "A motion or gripper command of one arm holds the other arm's pose and gripper command for those steps.",
            "Poses of both arms and of every sim.* object are in robot0's base frame (the connector frame).",
            "sim.apply_policy_action takes the env's full 14-number action (robot0's 7, then robot1's 7), world-frame "
            "deltas, or 7 numbers for arm 0 while arm 1 holds.",
        ]
        return digest
