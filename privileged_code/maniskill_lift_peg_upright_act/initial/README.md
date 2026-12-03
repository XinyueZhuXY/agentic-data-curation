# ManiSkill3 LiftPegUpright: initial privileged code

Graph-as-policy (GaP) privileged code. `workflow/workflow.json` is the graph, `workflow/scripts/` the node scripts,
`workflow/checkpoints/` diagnostic checks (evaluator-side only).

Subtasks (top-level nodes): `locate_peg` (table plane, peg axis and far end, fingertip offset and jaw axis from
depth), `grasp_peg` (small yaw, hover, descent capped at 8 steps, light grip 3 cm in from the far end, regrip for far
pegs), `stand_peg` (pivot the peg in the fingers along an arc, hang, up to three tilt corrections, release),
`verify_standing`.

Inputs: RGB-D images from `base_camera`, camera calibration, and proprioception. No privileged simulator state is read.

Held-out success: 497/500 (99.4%). Remaining failures: jaws closed above the peg after the capped descent,
peg slipped out of the light grip, and a diverging tilt correction.
