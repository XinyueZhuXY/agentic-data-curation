"""DexMimicGen Pouring scene. The tracked hand is the GR-1's left Fourier hand, which holds the cup."""
from __future__ import annotations

from .recorded_scene import DexterousHandScene

HAND = "gripper0_left_L_"
FINGERS = ("index", "middle", "ring", "pinky")


class Scene(DexterousHandScene):
    GRIP_SITE = "gripper0_left_grip_site"
    ARM = [f"robot0_l_{j}" for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow_pitch", "wrist_yaw",
                                     "wrist_roll", "wrist_pitch")]
    FINGER_JOINTS = [f"{HAND}{f}_proximal_joint" for f in FINGERS]
    THUMB = HAND + "thumb"
    FINGERS = [HAND + f for f in FINGERS]
