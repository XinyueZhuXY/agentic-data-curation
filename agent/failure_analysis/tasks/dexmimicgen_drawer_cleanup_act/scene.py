"""DexMimicGen Drawer Cleanup scene. The tracked hand is the left Inspire hand (robot1), which carries the mug."""
from __future__ import annotations

from .recorded_scene import PANDA_LIMITS, DexterousHandScene
from .scene_base import BODY

HAND = "gripper1_right_"
FINGERS = ("index", "middle", "ring", "pinky")


class Scene(DexterousHandScene):
    GRIP_SITE = HAND + "grip_site"
    ARM = [f"robot1_joint{i}" for i in range(1, 8)]
    ARM_LIMITS = PANDA_LIMITS
    FINGER_JOINTS = [f"{HAND}joint_l_{f}_proximal" for f in FINGERS]
    # the mug hangs on the four curled fingers, the thumb inside it: held = the index or middle finger and the ring or
    # little finger touch it
    THUMB = tuple(f"{HAND}l_{f}" for f in ("thumb", "ring", "pinky"))
    FINGERS = [f"{HAND}l_{f}" for f in ("index", "middle")]

    def robot_parts(self) -> dict[int, str]:
        """Both arms: the tracked left one (parts as in the base class) and the right one (robot0): 'fingers', 'right
        hand' or 'right arm (<link>)'."""
        m, out = self.model, super().robot_parts()
        names = self.names(BODY, m.nbody)
        root = next(int(m.body_rootid[b]) for b, n in enumerate(names) if n == "robot0_base")
        for g in range(m.ngeom):
            b = int(m.geom_bodyid[g])
            if int(m.body_rootid[b]) == root:
                n = names[b] or "link"
                out[g] = (f"right arm ({n.split('_')[-1]})" if not n.startswith("gripper0") else
                          "fingers" if any(f in n for f in ("thumb", *FINGERS)) else "right hand")
        return out
