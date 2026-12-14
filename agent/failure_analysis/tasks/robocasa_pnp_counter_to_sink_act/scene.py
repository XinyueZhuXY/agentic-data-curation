"""RoboCasa kitchen scene. The tracked hand is the PandaOmron's parallel gripper."""
from __future__ import annotations

from .recorded_scene import PANDA_LIMITS, RecordedScene


class Scene(RecordedScene):
    GRIP_SITE = "gripper0_right_grip_site"
    ARM = [f"robot0_joint{i}" for i in range(1, 8)]
    ARM_LIMITS = PANDA_LIMITS
    FINGER_JOINTS = [f"gripper0_right_finger_joint{i}" for i in (1, 2)]

    def finger_side(self, geom, body):
        return ("left" if geom.startswith("gripper0_right_finger1") else
                "right" if geom.startswith("gripper0_right_finger2") else None)
