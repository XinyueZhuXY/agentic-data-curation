# Data format

`fx fetch data D` copies the demos (without images) into `results/data/D/demo.hdf5`: robomimic layout: per demo
`actions` (28 numbers per step, as the policy outputs: the privileged code's commands), `executed_actions` (what was
executed: the same without noise / pushes), `states`, `obs` (`hand_qpos` (28 joint positions, the policy's proprio),
`palm_pos` (3), `palm_xmat` (9): the palm site S_grasp), `step_index` + attribute `step_names` = which privileged code
step was running, `perturbed`, `rewards`, `dones`, `model_file`, `seed`. The training file `images.hdf5` (on the GPU
machines) adds `obs/vil_camera_image` and `obs/fixed_image`, 224x224 RGB, rendered from the recorded states.

## Recorded states

`states` = [time, qpos (30), qvel (30), door frame position (3)]: qpos / qvel are the 28 robot joints, then
`door_hinge` and `latch`. An episode's `model_file` attribute is its scene's MuJoCo model as an XML string (the door
position already in it): `mujoco.MjModel.from_xml_string(xml)`, then `qpos = s[1:31]`, `qvel = s[31:61]` and
`mj_forward`. You can replay recorded states and compare policy and privileged code. Development evaluations store the
same `states` (rollouts/shard_00.hdf5, groups ep_<seed>).
