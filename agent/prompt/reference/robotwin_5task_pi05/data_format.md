# Data format

`fx fetch data D` copies the demos (without images) into `results/data/D/demo.hdf5`: per demo `actions` (14 joint targets: left arm 6, left gripper, right arm 6, right gripper), `commanded`, `states` (RoboTwin's flat SAPIEN state; attribute `state_layout`), `obs/qpos`, `step_index` + attribute `step_names` (the graph's nodes), `perturbed`, attributes `seed`, `task`, `task_id`; camera images stay on the GPU machine.

## Recorded states

`states` are RoboTwin's flat SAPIEN states; this machine has no SAPIEN, so analyse the recorded joint and object trajectories directly (object poses are in the state, see `state_layout`).
