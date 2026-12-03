# RoboTwin 2.0: Pick Dual Bottles (Diffusion Policy)

| Privileged code | Benchmark data | Initial code data | Final code data |
|---:|---:|---:|---:|
| 99.2 | 41.5 | 85.5 | **100.0** |

Held-out success (%) on 200 held-out scenes; privileged code on 500 held-out scenes.

**What the agent changed:**
- **Deeper grasp** (`deep15`): the gripper centre now goes 1.4 cm past the bottle axis (was 1 cm short of it),
  because policies' hands often stopped short on the approach and then lost a bottle after closing.
- **Depth kept small:** 1.4 cm is the deepest offset at which the palm barely pushes the bottle before closing. Only
  `plan_bottle_grasps.py` changed.
- **More demonstrations:** 100 instead of the official 50, because 50 demonstrations plateaued with the deeper grasp.

**Final data and training:** 100 clean demonstrations from `deep15`; official RoboTwin Diffusion Policy recipe, 600
epochs, last checkpoint.
