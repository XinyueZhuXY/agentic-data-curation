# Data format

`fx fetch data D` copies the demos (without images) into `results/data/D/demo.hdf5`: per demo `actions` (14, the privileged code's commands), `executed` (what ran: + noise / pushes), `states` ([time, qpos, qvel] of the ACT repo's `bimanual_viperx_insertion.xml`, attribute `model_file`), `obs/qpos`, `obs/qvel` (14 each), `step_index` + attribute `step_names` (the graph node running), `perturbed`, attributes `seed`, `graph_steps`, `padded_steps`, `perturbations`, `events`; the top-camera images are rendered on the GPU machine into `act/episode_<i>.hdf5` (the training format) and are not fetched (use `fx video`).

## Recorded states

`states` are [time, qpos, qvel] of the episode's MuJoCo model (`model_file`; the scene's meshes ship with `tools/failure_analysis/aloha_assets/`), so you can replay recorded states with `mujoco` and compare policy and privileged code.
