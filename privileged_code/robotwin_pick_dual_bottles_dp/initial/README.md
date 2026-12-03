# Initial privileged code: RoboTwin 2.0 Pick Dual Bottles

Vision-only GaP privileged code written by the coding agent for the bimanual robot. Inputs: RGB-D images, camera
calibration and proprioception (no simulator object poses).

The graph in `workflow/` chains three subtasks: `perceive_bottles` (locate both bottles in the depth images) ->
`grasp_bottles` (one bottle per arm, side grasp) -> `lift_and_carry`. Each subtask has a checkpoint in
`workflow/checkpoints/`.

Held-out success: 496/500 (99.2%).
