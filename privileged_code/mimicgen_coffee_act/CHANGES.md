# MimicGen: Coffee D1 (ACT, LeRobot)

| Privileged code | Benchmark data | Initial code data | Final code data |
|---:|---:|---:|---:|
| 98.6 | 45.0 | 42.5 | **98.5** |

Held-out success (%) on 200 held-out scenes; privileged code on 500 held-out scenes.

**What the agent changed:**
- **Scripted privileged code** (`s5`, `final/program.py`) replaces the GaP graph: smooth proportional moves, each step
  ending on a visible condition, and closed-loop alignment of the pod over the holder, because the initial graph held
  the arm still several times per demonstration with nothing visibly changing and failed under execution noise. It
  reads the pod and holder poses from the simulator.
- **One continuous wrist-angle rule** instead of two grasp modes, because policies failed most often in the rarer mode.
- **Lid closed along an arc around the hinge,** because a fixed-height sweep jammed in about 8% of scenes.
- **Noise injection 0.05,** because policies trained on clean data released the pod 5-20 mm off the holder axis,
  beyond its tolerance of about 5 mm.
- **2 actions per chunk** (official 20), because the reactive demonstrations need frequent replanning; checkpoint at
  50k of the 100k training steps.

**Final data and training:** 992 demonstrations from `s5` with noise 0.05; official ACT recipe, 50k-step checkpoint,
2 actions per chunk.
