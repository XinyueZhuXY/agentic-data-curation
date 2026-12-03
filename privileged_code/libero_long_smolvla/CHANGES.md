# LIBERO-Long: 10 tasks (SmolVLA)

| Task | Privileged code | Benchmark data | Initial code data | Final code data |
|---|---:|---:|---:|---:|
| Soup and Sauce in Basket (t0) | 100.0 | 62 | 14 | 92 |
| Cheese and Butter in Basket (t1) | 98.4 | 78 | 62 | 84 |
| Moka Pot on Stove (t2) | 100.0 | 80 | 52 | 94 |
| Bowl in Drawer (t3) | 99.6 | 92 | 60 | 96 |
| Two Mugs on Plates (t4) | 100.0 | 72 | 42 | 98 |
| Book in Caddy (t5) | 100.0 | 92 | 36 | 100 |
| Mug on Plate, Pudding (t6) | 98.4 | 42 | 28 | 98 |
| Soup and Cheese in Basket (t7) | 99.8 | 66 | 14 | 90 |
| Both Moka Pots on Stove (t8) | 100.0 | 54 | 0 | 94 |
| Mug in Microwave (t9) | 99.4 | 76 | 26 | 90 |
| **Suite mean** | **99.6** | **71.4** | **33.4** | **93.6** |

Held-out success (%) on 500 held-out generated scenes (50 per task).

**What the agent changed:**
- **All tasks** (`v1`): each gripper close or open was followed by a fixed hold of zero commands after the fingers had
  stopped, and policies froze at those points; the gripper is now commanded only until the jaw gap stops changing.
- **t0 Soup and Sauce in Basket** (`v3`): the soup grasp is 1 cm deeper, because policies closed 2-4 cm too high; extra demonstrations.
- **t6 Mug on Plate, Pudding** (`v3`): the chord rim grasp tolerated only about 4 mm of error and policies closed about 13 mm
  out; it is replaced by a radial rim grasp with one finger inside the mug; extra demonstrations.
- **t9 Mug in Microwave** (`v2`): the door-widening step ran only when the door looked less than about 103 degrees open, a
  hidden mode switch; it now always runs; extra demonstrations.
- **t1-t5, t7, t8:** only the all-task gripper change.
- **Training:** 25 actions per chunk (official 1), the best chunk length for these policies, and 200k steps (8x the
  official 25k), because the larger data set helped only with long training.

**Final data and training:** 3,099 demonstrations, about 300 per task: 1,156 from `v1` (t1-t5, t7, t8), 1,494 from
`v3` (all tasks) and 449 more from `v3` (t0, t6, t9); official SmolVLA recipe, 200k steps, last checkpoint. `final/`
holds `v3` for every task; for t1-t5, t7 and t8 it is identical to `v1`, so `scripts/collect.py --setting
libero_long_smolvla` rebuilds all four collections from `final/` (`scripts/settings.py`): 400 and 1,200 scenes split
over the ten tasks in the official proportions, of which the shares of t1-t5, t7 and t8 are collected (291 and 874
scenes; 287 and 869 successful demonstrations in the final code data), 1,500 scenes of all ten tasks (1,494) and 450
scenes of t0, t6 and t9 (449).
