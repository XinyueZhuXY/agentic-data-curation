# ALOHA Insertion: initial privileged code

Graph-as-policy (GaP) privileged code for bimanual peg-in-socket insertion. `workflow/workflow.json` is the graph;
`workflow/scripts/` holds the node scripts and `workflow/checkpoints/` diagnostic checks (evaluator-side only).
`workflow/build_workflow.py` regenerates the graph with the GaP builder.

Subtasks (top-level nodes): `locate_parts` (table fit, peg and socket found by height and size, fused over cameras),
`grasp_parts` (both arms grasp along the part axis), `present_parts` (carry both parts in the air to a stand-off),
`align_insert` (look, correct the peg hand until within 1.5 mm / 1.5 deg, push 35 mm along the hole axis, one retry).

Inputs: RGB-D images from the fixed cameras, camera calibration, and proprioception. No privileged simulator state is read.

Held-out success: 500/500 (100.0%).
