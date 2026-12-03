# RoboTwin 2.0, 5 tasks, pi0.5 (openpi, full fine-tune)

One GaP program of privileged code per task. The task names are the ones used in the paper's results table.

| task id | task | perception | initial privileged code (500 held-out scenes) |
|---|---|---|---|
| click_bell | Click Bell | privileged profile, vision only at runtime | 500/500 |
| turn_switch | Turn Switch | privileged profile, vision only at runtime | 493/500 |
| move_can_pot | Move Can to Pot | privileged profile, vision only at runtime | 500/500 |
| pick_dual_bottles | Pick Dual Bottles | vision profile | 496/500 |
| blocks_ranking_size | Blocks Ranking by Size | privileged profile, vision only at runtime | 498/500 |

"Vision only at runtime": no node of the initial code calls a `sim.*` tool; privileged state appears only in
validation checkpoints and diagnostic scripts.

## Layout
- `initial/<task id>/`: the initial privileged code. `workflow/` is the GaP graph (`workflow.json`, `scripts/`,
  `checkpoints/`), `gap_program.json` the harness entry.
- `initial/<task id>/REPORT.md`: the authoring report of the initial privileged code of each task (results, how the graph works,
  remaining failure modes); an agent workspace has it as `reference/gap/<task id>/REPORT.md`.
- `final/<task id>/`: the final privileged code of every task (turn_switch: `v5sw`; move_can_pot: `v2can`;
  pick_dual_bottles: `v2dual`; click_bell and blocks_ranking_size unchanged from the initial code).
- `CHANGES.md`: results, what the agent changed per task, and the final data and training.

Policies are π0.5 full fine-tunes (`policies/recipes/pi05_robotwin_full.yaml`, openpi `pi05_aloha_full_base`, 40k steps);
results are in `CHANGES.md`.

The final turn_switch program reads the simulator's success flag (`sim.get_success`) in its done-check after a
press; the press itself is vision-driven. Placeholders: `${GAP_HARNESS_ROOT}` (GaP harness checkout),
`${GAP_PYTHON}` (its Python interpreter).
