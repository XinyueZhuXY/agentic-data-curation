# ManiSkill3: LiftPegUpright (ACT, LeRobot)

| Privileged code | Benchmark data | Initial code data | Final code data |
|---:|---:|---:|---:|
| 99.4 | 51.5 | 97.0 | **98.0** |

Held-out success (%) on 200 held-out scenes; privileged code on 500 held-out scenes.

**What the agent changed:**
- **Descent ends at the grasp pose:** the descent was capped at 8 steps and the jaws closed wherever the hand was; it
  now continues until within 6 mm, because policies closed several cm too high.
- **Grip point 4 cm (was 3 cm) in from the peg end,** because policies gripped at the end and dropped the peg during
  the stand-up.
- **Closed-loop grasp** (`g2`): the program re-measures the peg from depth at a 7 cm hover and re-centres before
  descending (`replan_grasp.py`), because for pegs near the edges policies stopped about 2.5 cm short of the peg, a
  state the demonstrations never showed.
- **State disturbances:** in half of the episodes the peg is moved 25 mm sideways at the start of the approach, so the data
  contain the correction from that state.
- **Checkpoint at 80k of the 100k training steps.**

**Final data and training:** 1,000 demonstrations from `g2`, half with a state disturbance; official ACT recipe, 80k-step
checkpoint, 20 actions per chunk.
