# Data format

`fx fetch data D` copies the demos (without images) into `results/data/D/demo.hdf5`: per demo (10 Hz, one row per policy decision = every 6 control steps): `actions` (14: both arms' joint targets 6 control steps later + gripper commands), `obs/state` (14: both arms' joints + grippers), `obs/eye_in_hand_left_rgb`, `obs/eye_in_hand_right_rgb` (180x320), `states` (the simulator's joint_q: arm and finger coordinates, then the scissors' x y z qx qy qz qw), `executed_actions` (14: the target actually commanded; differs from `actions` only under --action-noise / --perturb), `perturbed` (per frame), `step_index` + attribute `step_names` (the GaP node running), attributes `seed`, `perturbations` (json); camera images stay on the GPU machine.

## Recorded states

`states` are the simulator's joint coordinates; this machine has no simulator, so analyse the recorded joint and object trajectories directly (the scissors' pose is in the last 7 numbers of each state).
