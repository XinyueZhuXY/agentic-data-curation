# Data format

`fx fetch data D` copies the demos (without images) into `results/data/D/demo.hdf5`: robomimic layout: per demo
`states`, `actions` (24 numbers per step, as the policy outputs), `obs` (the robot observations listed in
`privileged_code_graph.md`), `step_index` + attribute `step_names` = which privileged code step was running,
`perturbed`, `model_file`, `seed`. The training file `images.hdf5` (on the GPU machines) adds `obs/<camera>_image`,
224x224 RGB, for `agentview`, `robot0_eye_in_right_hand` and `robot0_eye_in_left_hand`, rendered from the recorded
states.

## Recorded states

An episode's `model_file` attribute rebuilds its MuJoCo scene (`mujoco.MjModel.from_xml_string`) and `states` are
[time, qpos, qvel], so you can replay recorded states and compare policy and privileged code.
