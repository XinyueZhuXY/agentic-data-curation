# Insert Plate task package (RoboSimStudio)

Task id `insert_plate_real/nominal_dr` under the task root `benchmarks/robosimstudio/twin_tasks`, a simulation digital
twin of a real bimanual i2rt YAM cell. A cork plate lies on a stack of two boxes and a bamboo dish rack stands on the
mat. The goal is the plate standing upright in the rack.

The cell is the one of `../tape_v3_real` (arms, physics arrangement, command path, cameras, renderer, appearance and
policy sensor model, imported through `core/shared.py`). This folder adds the plate, the box stack, the rack and their
randomization (`core/randomize.py`, `core/randomization.yaml`, described in `randomization.md`).

Success (`nominal_dr.task`, `core/checker.py`): the plate's disc within 35 degrees of vertical and across the rails,
its lowest rim point within 30 mm of the rail tops, touching the rack and neither the boxes nor a gripper, and at rest
for 0.5 s of simulated time.

Per-seed scene variants are written to `core/assets/dr/` (with a lock per seed) and can be deleted; they are rebuilt
deterministically.
