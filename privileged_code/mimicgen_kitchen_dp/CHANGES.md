# MimicGen: Kitchen D1 (Diffusion Policy, LeRobot)

| Privileged code | Benchmark data | Initial code data | Final code data |
|---:|---:|---:|---:|
| 98.2 | 61.0 | 33.5 | **98.0** |

Held-out success (%) on 200 held-out scenes; privileged code on 500 held-out scenes.

**What the agent changed:**
- **Stove-switch push ends at the stop** (capped at 20 steps), because in about a fifth of the demonstrations the
  finger kept pressing for about 115 steps until a timeout.
- **Pot lowered from 15 mm and released at once,** because the hand kept pressing the resting pot until a timeout and
  one policy held the pot pressed on the stove for hundreds of steps; the hold after the gripper closes is also cut from 15 to 8 steps.
- **One bread grasp** (`t5_fixyaw`): always across the short side at the hand's start heading, because policies
  hovered between the two grasp modes and wrist angles of the initial code.
- **Noise injection 0.05,** because failed rollouts drifted off the program's path and never returned.
- **Trained longer:** 500k steps (5x official), because the official schedule was far from converged on this
  8-stage task.

**Final data and training:** 982 demonstrations from `t5_fixyaw` with noise 0.05; official Diffusion Policy recipe,
500k steps, last checkpoint.
