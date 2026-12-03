# MimicGen Coffee D1: initial privileged code

Graph-as-policy (GaP) privileged code. `workflow/workflow.json` is the graph, `workflow/scripts/` the node scripts,
`workflow/checkpoints/` diagnostic checks (evaluator-side only), `workflow/build_workflow.py` the builder.
`gap_program.json` points the collection harness at the GaP runtime (`GAP_HARNESS_ROOT`) and the task definition.

Subtasks (top-level nodes): `perceive_scene` (holder centre, machine yaw and pod pose from two scene cameras),
`grasp_pod` (pre-rotate at a hover, descend, centre, close), `insert_pod` (transport, register the held pod,
look-correct-look alignment over the holder, descend, release), `close_lid` (push the lid closed).

Inputs: RGB-D images (agentview, frontview), camera calibration, and proprioception. No privileged simulator state is read.

Held-out success: 493/500 (98.6%). Remaining failures: pod tipped in the grasp (2), wrist stall at the
largest hand yaw (2), machine-yaw or holder-rim perception rejected (2), machine knocked over during transport (1).
