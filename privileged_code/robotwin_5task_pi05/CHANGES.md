# RoboTwin 2.0: 5 tasks (π0.5, full fine-tune)

| Task | Privileged code | Benchmark data | Initial code data | Final code data |
|---|---:|---:|---:|---:|
| Click Bell (click_bell) | 100.0 | 48 | 100 | 100 |
| Turn Switch (turn_switch) | 98.6 | 50 | 22 | 92 |
| Move Can to Pot (move_can_pot) | 100.0 | 66 | 100 | 100 |
| Pick Dual Bottles (pick_dual_bottles) | 99.2 | 60 | 96 | 100 |
| Blocks Ranking by Size (blocks_ranking_size) | 99.6 | 14 | 96 | 92 |
| **Mean** | **99.5** | **47.6** | **82.8** | **96.8** |

Held-out success (%) on 50 held-out scenes per task. All policies use the same full fine-tune recipe; only the data differ.

**What the agent changed:**
- **Bell:** program unchanged from the initial code; 100 demonstrations instead of 50.
- **Switch** (`v5sw`): deeper presses with a short hold, a done-check at the stand-off (reads the simulator's success
  flag) followed by a deeper second press, and the arm chosen by the switch's side alone, because policies fell short
  of the rocker, idled after a missed press, and mixed the two arms near the table centre.
- **Can/pot** (`v2can`): sets the can down onto the table and lets it settle before opening the gripper, because
  policies opened the gripper before the can touched the table and tipped it over.
- **Bottles** (`v2dual`): lower lift and a level carry at 8 cm instead of climbing to 15 cm, because bottles pivoted in
  the jaws or dropped during the carry.
- **Blocks:** program unchanged from the initial code; 150 demonstrations, 100 of them with hand pushes at the
  grasps or the places.

**Final data and training:** 950 demonstrations in ten collections, all from `final/` (Bell and Blocks unchanged from
the initial code): Bell 100 (two clean collections of 50), Blocks 150 (50 clean, 40 with 12 mm hand pushes at the
grasps, 60 with 12 mm hand pushes at the places), Bottles 210 (150 clean, 60 with hand pushes of 15 mm at the approach
and 12 mm at the carry), Can/pot 210 (150 clean, 60 with 15 mm hand pushes at the approach and the carry), Switch 280
(200 clean, 80 with 15 mm hand pushes at the press); `scripts/collect.py --setting robotwin_5task_pi05` rebuilds them
(`scripts/settings.py`). openpi `pi05_aloha_full_base` full fine-tune (`policies/recipes/pi05_robotwin_full.yaml`), 40k steps,
50 actions per chunk.
