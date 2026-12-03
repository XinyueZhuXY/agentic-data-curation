# RoboSimStudio: Insert Plate (ACT, LeRobot)

| Privileged code | Benchmark data | Initial code data | Final code data |
|---:|---:|---:|---:|
| 99.4 | N/A | 16.0 | **95.0** |

Held-out success (%) on 200 held-out evaluation scenes; privileged code on 500 held-out scenes. The task is a
simulation digital twin of a real task and ships no demonstrations, so there are no benchmark data.

**What the agent changed:**
- **Side view of the insertion:** a new node, `place/side_view.py`, parks the left wrist camera beside the rack before
  the right arm inserts the plate, so the policy sees the plate's lower rim and the pegs it passes between. From the
  right wrist camera alone the insertion is hidden behind the plate.
- **Fewer and shorter settle holds:** arm settle waits are capped at 4 control steps (`common/plib.py`), the waits for
  the plate to come to rest are 6 to 8 steps (were 16 to 20), and the side alignment runs at most 3 rounds (was 5),
  so demonstrations carry no long holds whose length the policy cannot see.
- **More data:** 1,000 demonstrations (the initial code data have 200).
- **40 actions per chunk** (official 20) at evaluation, and the checkpoint at 50,000 of 100,000 training steps.

**Final data and training:** 1,000 demonstrations from the final privileged code in one collection, without noise or
pushes; official ACT recipe (100,000 steps), 50,000-step checkpoint, 40 actions per chunk.
