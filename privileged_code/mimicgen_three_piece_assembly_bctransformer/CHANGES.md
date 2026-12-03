# MimicGen: Three Piece Assembly D1 (BC-Transformer)

| Privileged code | Benchmark data | Initial code data | Final code data |
|---:|---:|---:|---:|
| 97.0 | 11.5 | 15.5 | **97.0** |

Held-out success (%) on 200 held-out scenes; privileged code on 500 held-out scenes.

**What the agent changed:**
- **Scripted privileged code** (`smooth_v8`, `final/program.py`) replaces the GaP graph: a fixed top-down hand and one
  fixed sequence of steps, each a proportional servo ending on a visible condition, because the initial
  demonstrations mixed random modes, a variable number of mating moves and stop-and-go commands.
- **Reach-limit fixes:** higher carry heights so the held piece clears the other piece, and a fixed hand tilt per
  piece near the reach limit, where a vertical hand drove the elbow onto its stop.
- **Noise injection at three levels** (0.05, 0.1, 0.15), because policies reached the base rim 7-17 mm off against a
  hole tolerance of about 6 mm; mixed levels beat any single level.
- **Trained longer:** 1M steps (5x official).

**Final data and training:** 1,000 demonstrations from `smooth_v8`, an equal mix of noise 0.05, 0.1 and 0.15;
official BC-Transformer recipe, 1M steps, last checkpoint.
