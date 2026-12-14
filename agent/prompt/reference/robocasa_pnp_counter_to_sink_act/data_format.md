# Data format

`fx fetch data D` copies the demos (without images) into `results/data/D/demo.hdf5`: robomimic layout: per demo
`states`, `actions` (12 numbers per step, as the policy outputs: arm OSC delta (6), gripper, base velocity (3), torso,
mode), `obs` (every low-dimensional observation of the environment at that step: `robot0_*` proprioception such as
`robot0_eef_pos`, `robot0_base_to_eef_pos`, `robot0_base_pos`, `robot0_gripper_qpos`, `robot0_joint_pos`, and the
objects' poses `obj_pos`, `obj_quat`, `distr_counter_pos`, `distr_sink_pos`, ...), `step_index` + attribute
`step_names` = which privileged code step was running, `perturbed`, `model_file`, `ep_meta` (RoboCasa's episode
metadata: layout, style, the sampled object instances, language), `seed`. The training file `images.hdf5` (on the GPU
machines) adds `obs/<camera>_image`, 128x128 RGB, for `robot0_agentview_left`, `robot0_agentview_right` and
`robot0_eye_in_hand`, rendered from the recorded states.

## Recorded states

An episode's `model_file` attribute rebuilds its MuJoCo scene (`mujoco.MjModel.from_xml_string`, after pointing the
asset paths at this machine's robosuite / robocasa packages)
and `states` are [time, qpos, qvel], so you can replay recorded states and compare policy and privileged code.
