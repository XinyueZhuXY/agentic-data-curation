# GaP graph privileged code (`workflow/` in a privileged code folder)

```
Collect demos from GaP graph privileged code on VABAR tool_hanging (RoboSimStudio / Newton).

    python -m benchmarks.vabar.collect TASK PROGRAM_DIR N OUT.hdf5 --seed-start S [--workers W] [--action-noise SIGMA]
        [--perturb SPEC ...] [--perturb-share P] [--check] [--max-attempts M] [--render-workers R]

TASK = scissors_level1 (tool_hanging/<TASK>). PROGRAM_DIR holds workflow/ (a GaP graph). Run under VABAR's
interpreter (VABAR_ROOT/.venv/bin/python) with one GPU in CUDA_VISIBLE_DEVICES.

The graph runs as VABAR's cell protocol runs graphs (`python -m vabar run --solve graph`, fleet waves of 8 worlds,
2 workers, lockstep clock, on-demand RTX observations, --motion curobo --no-privileged --perception vision
--no-suite-tools --settle-steps 60, budget COLLECT_MAX_STEPS control steps (default 8500)), with RoboSimStudio's state
recorder and --capture-state (per control step: joint targets, joint_q, body poses; graph tool spans with their GaP
node). Episode ids S, S+1, ... (VABAR samples the scene from seed + episode). Attempts go on in rounds until N
episodes succeed or M attempts are spent; only successful episodes are kept (first N by episode id).

The policy's observations are then rendered from the recorded states (render_offline.py: the policy's camera rig,
POLICY_CAMERAS, 320x180 RTX) and written by build_demos.py: per demo (10 Hz, one row per frame at control steps
0, 6, 12, ...): obs/<cam>_rgb, obs/state (14: both arms' joints + gripper), actions (14: the joint_position target
6 steps later), states (joint_q), step_index into attr step_names (the GaP node running), attrs seed, steps.
OUT is what the ACT trainer reads.

--check N: run N episodes, keep nothing, print `K/A succeeded`. Collect prints `attempts A kept K`.
  --seeds A,B,..   (check) run exactly these episodes (scene seeds), in this order (N = their count).
  --record K [--record-out FILE]   (check) the first K episodes and every failed one (the first 50 in seed order) are
                   rendered like collected demos (render_offline.py + build_demos.py --check-record) into FILE
                   (default OUT) as data/ep_<seed>: the demos' layout (obs/<cam>_rgb, actions, states, step_index ...)
                   plus attr success, for `fx video --check JOB --seed S`.

Noise and pushes (benchmarks/robosuite_common/perturb.py semantics on absolute joint targets, as
benchmarks/yamlab/collect.py; implemented in perturb_hook.py, installed in the run's processes through
perturb_site/sitecustomize.py only when one of these flags is given):
  --action-noise SIGMA   execute clean + N(0, SIGMA^2) rad on the 12 arm joint targets of every 60 Hz control step (grippers
                         not noised; clipped to the joint limits). The recorded action stays the privileged code's clean target
                         (DART-style: the following frames show the recovery). SIGMA in [0, 0.2].
  --perturb STEP:hand|hand_left|hand_right:MM[:DIR[:STEPS]]   when the graph first enters node STEP (node id, or its last /
                         first dotted part, as in the demos' step_names: e.g. grasp.lift, lift, or hang = the first node run
                         in the hang subgraph), push that hand's tool centre MM mm (DIR side|up|down|any, world frame;
                         `hand` = the arm that moved most over the last 10 steps) over STEPS control steps (default 10):
                         the joint offset of that displacement (orientation held; damped least squares on the twin's
                         forward kinematics at the clean target) ramps in over 3 steps, holds, and ramps out by the end.
  --perturb STEP:object:MM[:DIR]   move the scissors' free joint MM mm once (velocities zeroed) before the next step.
  --perturb-share P      share of episodes perturbed (default 1; drawn per scene: default_rng(episode).random() < P).
Noise and pushes act on the executed joint targets only (between the fleet's control stage and its physics step; the
clean targets are written back before the snapshot the recorder reads). Per demo then also: executed_actions [F,14] (the
target executed at the label's step), perturbed [F] (a push acted in the frame's 6 steps), attrs perturbations (JSON:
step_name, node, kind, mm, dir, t (60 Hz step), frame, vector_mm, arm, dq, steps, solver, tcp_mm), action_noise.
Both modes always print `perturbed episodes completed P/Q` (robosuite_common/perturb.py episodes_line: Q = episodes a push
or object move acted in, P = those that succeeded; 0/0 without --perturb). Without these flags nothing is installed;
executed_actions = actions and perturbed is all False.
Working files (tapes, renders): OUT's folder /_work.
```

## GaP on this task

- The graph talks to the simulator only through VABAR's GaP connector: robot tools (`robot.get_observation`,
  `robot.get_ee_pose`, `robot.go_to_pose`, `robot.go_to_pose_cartesian`, `robot.execute_trajectory`,
  `robot.open_gripper` / `robot.close_gripper`, ...), motion tools (`motion.*`, cuRobo) and the perception tools of its
  skill registry (grounding-dino, sam3, geometry). `robot.get_observation` gives the robots' state and, per camera
  (`overhead`, `side`, `eye_in_hand_left`, `eye_in_hand_right`, 1280x720), RGB, metric depth, intrinsics and the camera
  pose. This graph is a vision graph: it has no simulator (`sim.*`) tools. What a demonstration records is the joint
  targets the tools command, every control step.
- `privileged_code/base/README.md` describes the initial privileged code.
- Privileged code folder with `workflow/workflow.json` is run as a graph on the GPU machine (`fx collect`, `fx code-check`).
