# Initial privileged code: MimicGen Kitchen (D1)

Vision-only GaP privileged code written by the coding agent. Inputs: RGB-D images, camera calibration and
proprioception (no simulator object poses).

The graph in `workflow/` chains the task's subtasks: `survey` -> `grasp_pot` -> `pot_to_stove` -> `stove_on` ->
`grasp_bread` -> `drop_bread` -> `regrasp_pot` -> `pot_to_serving` -> `stove_off`, with one retry subgraph each for
the bread grasp and the pot regrasp. Each subtask has a checkpoint in `workflow/checkpoints/`.

Held-out success: 491/500 (98.2%).
