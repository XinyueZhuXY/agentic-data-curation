# Initial privileged code: robomimic Square

GaP privileged code written by the coding agent. It reads simulator object poses (nut pose) and the robot's
proprioception, which are also part of the BC-RNN policy's observations.

The graph in `workflow/` chains five subtasks: `locate_nut` -> `grasp_handle` -> `carry_to_peg` -> `thread_on_peg`
-> `release_nut`. A grasp miss or a drop routes to a second instance of the grasp, carry, thread and release subgraphs.
The grasp closes on the handle bar; the nut is placed at yaw 180 deg (handle toward the robot), with large wrist
turns made in place as two half-turns. `build/` holds the builder script that generates `workflow/`.
Subgraph `skill` fields name GaP skill contracts and are metadata only.

Held-out success: 500/500 (100.0%).
