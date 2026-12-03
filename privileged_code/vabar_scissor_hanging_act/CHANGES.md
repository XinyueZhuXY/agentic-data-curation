# VABAR: Scissor Hanging, level 1 (ACT, LeRobot)

| Privileged code | Benchmark data | Initial code data | Final code data |
|---:|---:|---:|---:|
| 100.0 | 13.5 | 8.5 | **97.0** |

Held-out success (%) on 200 held-out scenes.

**What the agent changed:**
- **Blocked lowering step removed:** in most initial demonstrations `hang.lower` stalled on a hidden timeout because
  the bow already rested on the shank, then fell into a fast reset that yanked the scissors; every demonstration now
  ends with the designed release and retreat.
- **Shorter fixed waits:** gripper close 100 -> 40 and open 60 -> 30 control steps.
- **Offset-and-correct approach** (`v3_approach`): the hover is first reached at a random offset, then corrected
  slowly, then a slow descent, because policies grasped 10-20 mm off and the demonstrations never showed a correction.
- **More demonstrations:** 1,000, because smaller sets failed for scissors at the edge of the placement range.

**Final data and training:** 1,000 clean demonstrations from `v3_approach`; official ACT recipe, 100k steps, last
checkpoint, 20 actions per chunk.
