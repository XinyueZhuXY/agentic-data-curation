# LIBERO-Long (LIBERO-10), SmolVLA

One GaP program of privileged code per task. Task directories use the LIBERO-10 task index; the task names are the ones used
in the paper's results table.

| task id | task | instruction | initial privileged code (500 held-out scenes) |
|---|---|---|---|
| t0 | Soup and Sauce in Basket | put both the alphabet soup and the tomato sauce in the basket | 500/500 |
| t1 | Cheese and Butter in Basket | put both the cream cheese box and the butter in the basket | 492/500 |
| t2 | Moka Pot on Stove | turn on the stove and put the moka pot on it | 500/500 |
| t3 | Bowl in Drawer | put the black bowl in the bottom drawer of the cabinet and close it | 498/500 |
| t4 | Two Mugs on Plates | put the white mug on the left plate and put the yellow and white mug on the right plate | 500/500 |
| t5 | Book in Caddy | pick up the book and place it in the back compartment of the caddy | 500/500 |
| t6 | Mug on Plate, Pudding | put the white mug on the plate and put the chocolate pudding to the right of the plate | 492/500 |
| t7 | Soup and Cheese in Basket | put both the alphabet soup and the cream cheese box in the basket | 499/500 |
| t8 | Both Moka Pots on Stove | put both moka pots on the stove | 500/500 |
| t9 | Mug in Microwave | put the yellow and white mug in the microwave and close it | 497/500 |

## Layout
- `initial/<task id>/`: the initial privileged code. `workflow/` is the GaP graph (`workflow.json`, `scripts/`,
  `checkpoints/`), `task.json` the task specification it was written against, `gap_program.json` the harness entry,
  `final.json` its held-out result.
- `final/<task id>/`: the final privileged code (`v3`) used for the final training data; every task has one (for
  t1-t5, t7 and t8 identical to `v1`).
- `CHANGES.md`: results, what the agent changed per task, and the final data and training.

The programs see only camera images (agentview and wrist RGB, metric depth, intrinsics and poses, 512x512) and the
robot's own state. Scenes come from LIBERO's placement sampler seeded with the trial seed, never the official
initial states. Placeholders: `${GAP_HARNESS_ROOT}` (GaP harness checkout), `${GAP_SKILLS_ROOT}` (skill
registries), `${GAP_WORKSPACE}`, `${HF_HOME}`.
