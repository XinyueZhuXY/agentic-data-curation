# robomimic: Square (BC-RNN)

| Privileged code | Benchmark data | Initial code data | Final code data |
|---:|---:|---:|---:|
| 100.0 | 69.0 | 0.0 | **100.0** |

Held-out success (%) on 200 held-out scenes; privileged code on 500 held-out scenes.

**What the agent changed:**
- **Scripted privileged code** (`s4`, `final/program.py`) replaces the GaP graph: it moves and turns the wrist in one
  motion instead of long in-place half-turns, ends each step on a visible condition and retries after a visible miss,
  because initial policies failed mostly at the gripper close.
- **Deeper grasp:** the hand descends until the fingers rest on the table, because policies closed about 14 mm above
  the nut centre, while the handle spans only ±10 mm.
- **Centring funnel:** near the peg top the program descends only while the ring is centred, which makes it robust to
  execution noise.
- **Noise injection 0.1,** so demonstrations show corrections from off-nominal states; the largest single gain.
- **Trained longer:** 400k steps (2x official).

**Final data and training:** 200 demonstrations from `s4` with noise 0.1; official BC-RNN recipe, 400k steps, last
checkpoint.
