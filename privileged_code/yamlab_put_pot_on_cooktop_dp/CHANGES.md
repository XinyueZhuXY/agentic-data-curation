# SimScale: Put Pot on Cooktop (Diffusion Policy, LeRobot)

| Privileged code | Benchmark data | Initial code data | Final code data |
|---:|---:|---:|---:|
| 100.0 | 42.0 | 2.5 | **97.5** |

Held-out success (%) on 200 held-out scenes; privileged code on 500 held-out scenes.

**What the agent changed:**
- **Deeper grasp of the wire handles:** the wire is seated 5 cm (was 2 cm) behind the fingertips, because the open
  hands pushed the pot during the approach and the initial code was fragile under execution noise.
- **Hidden waits removed:** the hold after the lift and the wait before opening.
- **Low carry** (`v6`): the pot is carried straight to 4 cm above the place pose and lowered quickly, because policies
  hovered with the pot over the cooktop where the program used to stop and lower slowly.
- **Noise injection 0.01 rad** during collection.
- **12 actions per chunk** (official 8), which carries the policy through the remaining stops.

**Final data and training:** 100 demonstrations from `v6` with noise 0.01 rad; official Diffusion Policy recipe,
100k steps, last checkpoint, 12 actions per chunk.
