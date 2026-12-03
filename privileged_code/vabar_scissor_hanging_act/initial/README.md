# VABAR Scissor Hanging (level 1): initial privileged code

Graph-as-policy (GaP) privileged code. `workflow/workflow.json` is the graph and `workflow/scripts/` the node scripts.
Scripts under `scripts/diag/`, `scripts/reposition/`, `grasp/tilt_lift.py` and `grasp/step_lift.py` are not referenced
by the graph.

Subtasks (top-level nodes): `perceive_hook` (hook shank tip and axis), `perceive_scissors` (axis, handle end, blade
tip and bow apertures from the overhead camera), `grasp` (pinch across both handle bars, then a pivot lift about the
blade tip), `hang` (re-register the hang tilt in the wrist camera, insert over the shank, lower, release and retract),
`verify`, with up to three attempts.

Inputs: RGB-D images, camera calibration, and proprioception. No privileged simulator state is read.

Held-out success: 100.0%. In about 40% of episodes the `hang.lower` step is blocked by the bow
already resting on the shank and the graph ends through its reset path, although the scissors are hung.
