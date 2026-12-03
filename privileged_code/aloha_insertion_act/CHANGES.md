# ALOHA sim: Insertion (ACT, official)

| Privileged code | Benchmark data | Initial code data | Final code data |
|---:|---:|---:|---:|
| 100.0 | 22.5 | 37.0 | **99.5** |

Held-out success (%) on 200 held-out scenes; privileged code on 500 held-out scenes.

**What the agent changed:**
- **Larger stand-off before insertion** (`v2_standoff`): the program now holds the peg 6 cm (was 3 cm) from the
  socket while carrying and 5 cm (was 2 cm) while aligning and pushing, because failed policies stalled with the peg
  tip at the socket mouth while still off axis. Only `workflow/workflow.json` changed.
- **More demonstrations:** 507 instead of the official 50, the largest single effect.
- **Training:** 600 epochs on the larger set (official: 2,000 epochs on 50 demonstrations).
- **Checkpoint chosen by rollout evaluation** rather than validation loss, which picked weaker checkpoints; the
  final policy uses the last checkpoint.

**Final data and training:** 507 clean demonstrations from `v2_standoff`; official ACT recipe, 600 epochs, last
checkpoint.
