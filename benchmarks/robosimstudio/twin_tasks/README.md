# Simulation digital twins of two real tasks

A RoboSimStudio task root with two tasks on one twin of a real bimanual i2rt YAM cell. `insert_plate_real` shares the
cell (arms, cameras, mat, backdrop, command path, policy sensor model) with `tape_v3_real`, so both folders are needed.

| Task id | Setting | Task |
|---|---|---|
| `tape_v3_real/nominal_dr` | `robosimstudio_tape_in_drawer_act` | put the tape roll in the top drawer and close the drawer |
| `insert_plate_real/nominal_dr` | `robosimstudio_insert_plate_act` | stand the cork plate upright in the dish rack |

```python
import robosimstudio_bench as bench
bench.add_task_root("benchmarks/robosimstudio/twin_tasks")
env = bench.Env("insert_plate_real/nominal_dr", device="cpu", renderer="gl")
obs, info = env.reset(17)
```

Each task folder has a `randomization.md` (what a seed draws) and a `nominal_dr.task` (the goal).
