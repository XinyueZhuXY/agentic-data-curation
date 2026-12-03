# GaP graph privileged code (`workflow/` in a privileged code folder)

```
Collect demos from GaP graph privileged code on ALOHA sim insertion (ACT repo sim_env).

    collect.py TASK CODE_DIR N OUT.hdf5 --seed-start S [--workers W] [--action-noise SIGMA]
               [--perturb SPEC ...] [--perturb-share P] [--check [--seeds A,B,..] [--record K --record-out FILE]]
               [--max-attempts M]

TASK = insertion. CODE_DIR holds workflow/ (a GaP graph; skills/ beside it, if any, is searched before the task's
skill registries). The graph runs through sim_adapters/backends/aloha (env facade, connector, cameras, vision tool
filter and runtime guard). Interpreter: one with GaP and the ACT repo simulator; env: ALOHA_ACT_ROOT (the ACT repo).

Per control step: the command the graph sent (`actions`, float32, what a demonstration records), what was executed
(`executed_actions`, as on every benchmark; older files call it `executed`: the command + action noise /
hand push), the simulator state BEFORE the step (`states` = [time, qpos,
qvel]), the observation qpos/qvel (`obs/qpos`, `obs/qvel`), the GaP node running (`step_index` into attr
`step_names`, full node ids in first-run order) and `perturbed`. The graph is interrupted at its first successful
step (reward 4); the episode is then padded to the full 500 steps by holding the last command (step name
"hold (after success)"; ACT's loader needs equal-length episodes, and the official episodes are full length; attrs
`graph_steps`, `padded_steps`). Only successful episodes are written (--check: none; prints `K/A succeeded`).
Privileged code checks (--check): --seeds A,B,.. runs exactly those scenes (in that order); --record K keeps the first K
episodes and every failed one (the first 50 in seed order) in --record-out FILE (default OUT) as data/ep_<seed> (the
demo fields above plus attr success), for `fx video --check` (MuJoCo renders of `states`). Both print
`perturbed episodes completed P/Q` (robosuite_common/perturb.py episodes_line: Q = episodes a push / object move acted
in, P = those that succeeded; episodes drawn for a perturbation whose node never came are reported after it).
Images are not recorded here: `render_demos.py` replays the executed actions (and object pushes, attr `events`) in the
benchmark env on the GPU that trains/evaluates and writes the ACT-format episodes with the images the policy sees.

--action-noise SIGMA: executed = command + N(0, SIGMA) on the 12 arm joints (rad), each step.
--perturb STEP:hand_left|hand_right|hand:MM[:DIR[:STEPS]] (hand = hand_right, the peg's): when the graph first enters STEP (a node id, node name or
  subgraph name), push that hand MM mm (DIR side|up|down|any, default side) through a Cartesian offset on its commanded
  joints (gripper-link position Jacobian, damped least squares) over STEPS control steps (default 10), ramped in and
  out over 3 steps (robosuite_common/perturb.py: the same direction draw and ramp on every benchmark). --perturb STEP:object:MM[:DIR]: move the peg (STEP:peg:...) or socket (STEP:socket:...) or
  `object` (= peg) MM mm once when STEP starts. --perturb-share P: fraction of episodes perturbed (default 1).
```

## GaP on this task

- The graph sees the cameras (RGB, metric depth, intrinsics and camera poses of seven
  640x480 cameras: `top`, `angle`, `front_close`, `left_pillar`, `right_pillar`, `left_wrist`, `right_wrist`) and the
  robot's own readings (joints, TCP poses, grippers). The graph may read the cameras and also the simulator's state through the read-only `sim.*` tools. It may use the perception tools of the
  open-robot-skills registry (grounding-dino, sam3, geometry).
- It talks to the robot through the ALOHA connector: `robot.*` tools per arm (`arm_id` 0 = left, 1 = right:
  `robot.get_ee_pose`, `robot.go_to_pose`, `robot.go_to_pose_cartesian`, `robot.solve_ik`, `robot.execute_trajectory`,
  `robot.execute_bimanual`, `robot.step_joint_targets`, `robot.open_gripper` / `robot.close_gripper` /
  `robot.set_grip`, `robot.wait_steps`, ...) and planners (`motion.plan_linear`, `motion.plan_joint`) that turn a target
  into a dense joint trajectory, one waypoint per 50 Hz control step. Those per-step joint targets are the 14-number
  actions a demonstration records. Poses are world-frame poses of the public TCP.
- `privileged_code/base/README.md` describes the initial privileged code.
- Privileged code folder with `workflow/workflow.json` is run as a graph; `skills/` beside it, if present, is searched first.
- Perturbations on this bimanual task: `STEP:hand_left:MM` / `STEP:hand_right:MM` push the left (socket) / right (peg)
  hand (`hand` = `hand_right`); `STEP:object:MM` moves the peg. STEP is a node id (`subgraph.node`), a node name or a
  subgraph name.
