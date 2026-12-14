"""Adroit Door scene. The tracked hand is the Shadow hand; a recorded state ends with the door frame's position, which the
episode's model already contains. The arm's joints are the 4 of the floating arm and the 2 of the wrist."""
from __future__ import annotations

from .recorded_scene import DexterousHandScene


class Scene(DexterousHandScene):
    GRIP_SITE = "S_grasp"
    ARM = ["ARTz", "ARRx", "ARRy", "ARRz", "WRJ1", "WRJ0"]
    FINGER_JOINTS = ["FFJ2", "FFJ1", "MFJ2", "MFJ1", "RFJ2", "RFJ1", "LFJ2", "LFJ1"]

    def finger_side(self, geom, body):
        if geom.startswith("C_th"):
            return "left"
        return "right" if geom.startswith(("C_ff", "C_mf", "C_rf", "C_lf")) and "metacarpal" not in geom else None
