# RoboSimStudio Insert Plate: initial privileged code

Graph-as-policy (GaP) program. `workflow/workflow.json` is the graph, `workflow/scripts/` the node scripts.

Subtasks (top-level nodes): `survey` (plate on the box stack from the right wrist and scene cameras), `rack` (peg
rows, rail direction and the target slot from a top-down right wrist look), `pick` (the right arm pinches the plate
rim) and `place` (`carry_align`, then `insert_release`: the plate is carried over the slot, aligned, lowered between
the pegs and released upright).

Inputs: RGB-D images, camera calibration and proprioception, plus read-only simulator state (plate pose and bounds,
rack frame, success check) under the hybrid profile.

Held-out success: 497/500 (99.4%).
