# GaP graph privileged code (`workflow/` in a privileged code folder)

```
Collect demos from GaP graph privileged code on SimScale PutPotOnCooktop.

    python -m benchmarks.yamlab.collect TASK PROGRAM_DIR N OUT.hdf5 --seed-start S [--workers W]
        [--action-noise SIGMA] [--perturb SPEC ...] [--perturb-share P] [--check [--record K [--record-out FILE]]]
        [--max-attempts M] [--seeds a,b,...] [--profile vision|privileged] [--like REF_LEROBOT_DIR]

TASK = put_pot_on_cooktop. PROGRAM_DIR holds workflow/ (workflow.json, scripts/) and optionally skills/. Run under
SimScale's Isaac Sim interpreter with GaP installed; W Isaac Sim processes share the visible GPU. The graph runs
through sim_adapters/backends/yamlab: Episode = the evaluation
env (yam_env.make_env, num_envs 1, GPU PhysX, pot_033 + cooktop_033, grasp clamp on), the connector's robot.* tools,
the three 320x240 cameras with depth and calibration, proprioception; the read-only sim.* tools are hidden under the
vision profile. Scene = yam_env.scene_draws(seed) for seed = S, S+1, ... An episode ends when the env terminates
(success: pick latched, then place held 30 frames with both grippers released; or an object off the table) or at
5400 frames. Attempts go on until N episodes succeed or M attempts are spent (default 1.5 N + 16); only successful
episodes are kept, the first N by seed.

Recording follows SimScale's own LeRobot recorder: frame t = the observation returned by env.step of action t, with
action t; every frame is kept as executed.
OUT = demo.hdf5 without images, per demo (30 Hz): actions [T,14] (clean absolute joint targets [left arm 6, left
finger, right arm 6, right finger], fingers -0.0475 open .. 0 closed), obs/state [T,14], executed_actions [T,14],
states [T,30] (pot pose, cooktop pose (position, quaternion wxyz), left arm 6 + 2 finger joints, right arm 6 + 2),
final_state [30], step_index [T] into attr step_names (the GaP node running), perturbed [T], attrs seed,
num_samples, perturbations (json). The camera frames (top / left / right, 240x320 RGB) are streamed into OUT's
folder `lerobot/` (a LeRobot v3 dataset, stream_to_lerobot.py under LEROBOT_PYTHON); this is what the policy trains on.
Checks (--check): --seeds runs exactly those scenes; --record K writes the failed episodes (the first 50 in seed order)
and the first K to --record-out FILE (default OUT) as data/ep_<seed> (the fields above plus JPEG camera frames
obs/top, obs/left, obs/right and attr success).

--check: run N episodes (--seeds: exactly those scenes, in that order), keep nothing, print `K/A succeeded`; with
--record K the failed episodes (the first 50 in seed order) and the first K are written to FILE (default OUT) as
data/ep_<seed>: actions (the privileged code's commands), executed_actions, states, perturbed, step_index, attrs seed, success,
step_names, perturbations, and the policy's frames obs/top, obs/left, obs/right (JPEG bytes; `fx video --check`).
Collect prints `attempts A kept K`.

Recovery demos (benchmarks/robosuite_common/perturb.py semantics on absolute joint targets):
  --action-noise SIGMA    execute clean + N(0, SIGMA^2) rad on the 12 arm joint targets of every frame (fingers not
                          noised; the privileged code moves a joint by <= 0.03-0.08 rad per frame).
  --perturb STEP:hand|hand_left|hand_right:MM[:DIR[:STEPS]]   when the graph first enters node STEP, push that hand
                          MM mm (DIR side|up|down|any, world frame; `hand` = the arm that moved most over the last 10
                          frames) over STEPS frames: the joint offset of a tool-point displacement of MM mm (YAM IK at
                          the clean target) ramps in over 3 frames, holds, and ramps out by the end. The push is not the
                          program's: its tools keep planning and holding from its own targets (without the push), as
                          with a real push.
  --perturb STEP:object:MM[:DIR]   move the pot MM mm once (PROGRAM_DIR/gap_program.json "step_objects" may name
                          pot or cooktop).
  --perturb-share P       share of episodes perturbed (default 1; drawn per scene from the seed).
Both always print `perturbed episodes completed P/Q` (0/0 without --perturb): Q = episodes in which a push or object
move acted, P = those that succeeded; episodes drawn for a perturbation whose step never came are reported after it.
--profile: graph profile; the initial privileged code was authored under `vision`, final codes ran under
`privileged` (read-only sim.* tools available). Working files: OUT's folder /_work.
```

## GaP on this task

- The graph talks to the simulator only through the SimScale connector of sim_adapters
  (benchmarks/yamlab/gap/sl_backend): robot tools (`robot.get_observation`, `robot.get_ee_pose`, `robot.solve_ik`,
  `robot.plan_to_pose`, `robot.go_to_pose`, `robot.move_arms`, `robot.move_linear`, `robot.move_linear_both`,
  `robot.move_to_joints`, `robot.set_grip`, `robot.set_grips`, `robot.go_home`, `robot.wait_steps`, ...; every arm tool
  takes `arm_id`, 0 = left, 1 = right) and the tools of its skill registry (declared in the workflow's
  `requires.tools`). `robot.get_observation` gives both arms' joints, finger opening and tool poses and, per camera
  (`top`, `left_wrist`, `right_wrist`, 320x240 -- the policy's own images), RGB, metric depth, intrinsics and the
  camera pose. The graph may read the cameras and also the simulator's state through the read-only `sim.*` tools.
- Arm motion uses YAM kinematics from SimScale's robot model (IK; there is no collision checker) and every motion tool
  emits frames of the policy's own action: one frame = one 14-D absolute joint target sent through the evaluation
  env's `step` (30 Hz); grippers are commanded as a fraction (1 open .. 0 closed) and ramp by 0.05 per frame, and the env
  clamps further closing once it detects a grasp. A demonstration records each frame's action with the observation
  that frame produced, exactly as SimScale's own recorder pairs them. Poses are in the world frame (z up, table top
  z = 0.7517 m, arm bases at x = 0.2525, z = 0.76, left y = +0.305, right y = -0.305, facing +x); the tool frame the
  motion tools take is link_6's orientation with its origin between the open finger tips (fingers along its +z).
- `privileged_code/base/README.md` describes the initial privileged code.
- Privileged code folder with `workflow/workflow.json` (and optionally `skills/`) is run as a graph on the GPU machine
  (`fx collect`, `fx code-check`).
