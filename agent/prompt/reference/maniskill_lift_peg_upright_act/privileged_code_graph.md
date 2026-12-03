# GaP graph privileged code (`workflow/` in a privileged code folder)

```
Collect demos from GaP graph privileged code on ManiSkill3 LiftPegUpright-v1.

    python -m benchmarks.maniskill.collect lift_peg_upright PROGRAM_DIR N OUT.hdf5 --seed-start S [--workers W]
        [--action-noise SIGMA] [--perturb SPEC ...] [--perturb-share P] [--check [N]] [--max-attempts M]

PROGRAM_DIR holds workflow/ (a GaP graph: workflow.json, scripts/, checkpoints/), optionally skills/ (skill bundles
searched before the registries in GAP_SKILL_REGISTRIES) and gap_program.json
({"step_objects": {"<node>": "<actor>"}}). Runs under an interpreter with GaP and mani_skill 3.0.0b15 (SAPIEN
3.0.0b1, CPU PhysX) with one GPU visible for the cameras; the graph runs through sim_adapters/backends/maniskill.

The graph runs in the profile $GAP_GRAPH_PROFILE names, default vision (base_camera at 512x512 RGB + metric depth +
calibration, proprioception, robot.* / motion.* tools and the perception tools of the skill registry; hybrid adds the
read-only sim.* tools). The scene
is env.reset(seed) with seed = S, S+1, ...; every control step records the normalized pd_ee_delta_pose action sent to
env.step (what the policy outputs), the simulator state and the GaP node running (innermost node started last). An
episode ends at the first control step where ManiSkill's own success check holds; the graph's remaining steps are not
run. Attempts go on in rounds until N episodes succeed or M attempts are spent (default 1.5 N + 16); only successful
episodes are kept, the first N by seed.

Policy observations are then rendered at 128x128 in the policy's environment (obs rgb, sensor shader "default", CPU
simulation): every recorded simulator state is re-rendered (render_states.py: reset(seed), set_state_dict(state_t),
get_obs()); an episode is kept only if its last state passes the success check.

demo.hdf5, per demo (20 Hz, one row per control step): actions [T,7], obs/base_camera_image [T,128,128,3] uint8,
obs/qpos [T,9], obs/qvel [T,9], obs/tcp_pose [T,7] (the policy's state = qpos|qvel|tcp_pose), states [T,57] (flat
simulator state before each action: peg, table-workspace (13 each: position, quaternion wxyz, linear and angular
velocity), then the robot (31: root pose and velocity, 9 joint positions, 9 joint velocities)), final_state [57],
step_index [T] into attr step_names (the GaP node running; a node's k-th visit, k >= 2, is "node#k"), attrs seed,
num_samples.

--check: run N episodes, keep nothing, print `K/A succeeded`. A collect prints `attempts A kept K`.
  --seeds A,B,..   (check) run exactly these scenes, in this order (N = their count).
  --record K [--record-out FILE]   (check) keep the first K episodes and every failed one (the first 50 in seed order)
                   in FILE (default OUT) as data/ep_<seed>: the demos' layout (policy frames re-rendered, clean
                   actions, executed_actions, states, step_index/step_names, perturbed) + attrs seed, success.

Recovery demos (benchmarks/robosuite_common/perturb.py semantics, applied between the graph and env.step):
  --action-noise SIGMA    execute clean + N(0, SIGMA^2) on the 6 pose dims of the normalized action (1 unit = 0.1 m
                          or 0.1 rad; clipped to [-1, 1]); the gripper is not noised. `actions` records the graph's
                          clean command; the executed one is in `executed_actions`.
  --perturb STEP:hand:MM[:DIR[:STEPS]]   when the graph first enters node STEP (node id, node name or subgraph name),
                          push the hand MM mm (DIR side|up|down|any) over STEPS control steps (default 10): the
                          commanded position is offset by w_k * MM (w ramps 0->1 over 3 steps, holds, ramps out over
                          the last 3; MM mm = MM/100 action units), so the hand is held MM mm off the graph's goal and
                          released (measured: 8/18/28 mm at the hold's end for 10/20/30; per-step increments summing
                          to MM were cancelled by the graph's next commands: 1-3 mm). Labels stay clean.
  --perturb STEP:object:MM[:DIR]   move the object MM mm once (velocity zeroed) right before the next control step.
                          The object is step_objects[STEP] if given, else the peg.
  --perturb-share P       share of episodes perturbed (default 1; drawn per scene from the seed).
Per demo then also: executed_actions [T,7], perturbed [T], attr perturbations (json). Both always print
`perturbed episodes completed P/Q` (robosuite_common/perturb.py episodes_line; 0/0 without --perturb). Working files:
OUT's folder /_work.
```

## GaP on this task

- The graph talks to the simulator only through GaP's robosuite connector on ManiSkill's environment: robot tools
  (`robot.get_observation`, `robot.get_ee_pose`, `robot.go_to_pose`, `robot.go_to_pose_cartesian`,
  `robot.open_gripper` / `robot.close_gripper`, ...) and the perception tools of its skill registry (Grounding DINO,
  SAM3, geometry). `robot.get_observation` gives the robot's state and, for the one camera (`base_camera`, 512x512),
  RGB, metric depth, intrinsics and the camera pose. The graph may read the cameras and also the simulator's state through the read-only `sim.*` tools.
  Motion tools turn a target pose into 7-number arm commands ([dx, dy, dz, dax, day, daz,
  gripper], robot-base frame, +1 closes); each is converted to ManiSkill's normalized `pd_ee_delta_pose` action (what
  the policy outputs), which is what a demonstration records. Poses are in the connector frame (the robot base,
  0.615 m behind the world origin; the table top is at z = 0), TCP convention of the connector (the hand flange, the
  finger pads 0.107 m below it). The episode has only 100 control steps (5 s), so motions must be short.
- `privileged_code/base/README.md` describes the initial privileged code.
- Privileged code folder with `workflow/workflow.json` (and optionally `skills/`) is run as a graph on the GPU machine
  (`fx collect`, `fx code-check`).
