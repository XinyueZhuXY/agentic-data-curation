"""RoboCasa GR-1 tabletop scene. The tracked hand is the GR-1's right Fourier hand, which carries the object."""
from __future__ import annotations

from .recorded_scene import DexterousHandScene
from .scene_base import BODY

HAND = "gripper0_right_R_"
FINGERS = ("index", "middle", "ring", "pinky")


class Scene(DexterousHandScene):
    GRIP_SITE = "gripper0_right_grip_site"
    ARM = [f"robot0_r_{j}" for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow_pitch", "wrist_yaw",
                                     "wrist_roll", "wrist_pitch")]
    FINGER_JOINTS = [f"{HAND}{f}_proximal_joint" for f in FINGERS]
    THUMB = HAND + "thumb"
    FINGERS = [HAND + f for f in FINGERS]

    def robot_parts(self):
        """Without the feet: the lower body is fixed, and they rest against the counter's cabinets in every frame."""
        return {g: part for g, part in super().robot_parts().items()
                if "foot" not in self.name(BODY, self.model.geom_bodyid[g])}
