# Data format

`fx fetch data D` copies the demos (without images) into `results/data/D/demo.hdf5`: LIBERO layout: per demo `actions`, `states` (flattened MuJoCo state), `obs` (`ee_states`, `gripper_states`), `step_index` + attribute `step_names` = which privileged code node was running, `perturbed`, `seed`, `task_id`, `language`, `model_file`.

## Recorded states

An episode's `model_file` attribute rebuilds its MuJoCo scene (`mujoco.MjModel.from_xml_string`; its mesh paths are the GPU machine's) and `states` are [time, qpos, qvel], so you can replay recorded states and compare policy and privileged code.
