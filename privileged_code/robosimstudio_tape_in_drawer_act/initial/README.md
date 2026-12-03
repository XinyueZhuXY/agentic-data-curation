# RoboSimStudio Tape in Drawer: initial privileged code

Graph-as-policy (GaP) program. `workflow/workflow.json` is the graph, `workflow/scripts/` the node scripts
(`tapelib.py` holds the shared helpers).

Subtasks (top-level nodes): `survey` (arm kinematics, tape ring from the scene and left wrist cameras, drawer from the
right wrist depth), `right_pick` (the right arm pinches the tape rim from above and lifts), `place` (the ring is
carried level over the open drawer, lowered and released) and `close_drawer` (the drawer is pushed closed).

Inputs: RGB-D images, camera calibration and proprioception, plus read-only simulator state (tape and drawer poses,
drawer joint) under the hybrid profile.

Held-out success: 491/500 (98.2%).
