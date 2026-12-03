# GaP graph privileged code (`workflow/` in a privileged code folder)

```
Collect demos from a RoboTwin privileged code, optionally with action noise and perturbations.

  python -m benchmarks.robotwin.collect TASK PROGRAM_DIR N OUT.hdf5 --seed-start S [--action-noise SIGMA]
      [--perturb SPEC ...] [--perturb-share P] [--workers K] [--gpus 0,1] [--task-config demo_clean]
      [--check [--seeds A,B,..] [--record K [--record-out FILE]]]
  python -m benchmarks.robotwin.collect multitask PROGRAM_DIR N OUT.hdf5 --seed-start S [same flags]   (multitask.py)

PROGRAM_DIR is GaP graph privileged code: PROGRAM_DIR/workflow/workflow.json plus PROGRAM_DIR/gap_program.json
{"self_learning": {"task": TASK_JSON, "profile": "vision"}, "render_cap": 2, "python": PY}
(TASK_JSON relative to sim_adapters/tasks/; PY, optional, may use $GAP_PYTHON: an interpreter with RoboTwin and GaP,
collect.py re-executes itself under it when this one lacks GaP). The graph runs through the RoboTwin connector of
sim_adapters (sim_adapters/backends/robotwin: RoboTwin's own
move()/planner calls, the env built by this folder's rt_common, the profile's tool filter) in one pass; frames are
recorded by code_hooks at RoboTwin's own recording points, step names = the graph's nodes (`<subgraph>.<node>`).
Success = check_success() when the graph finishes, within the task's evaluation step limit. --check runs the
episodes and keeps nothing (code checks; any program, with the same --action-noise / --perturb / --perturb-share
semantics as a collect: code_check.py uses it for noisy/pushed checks).
Check options: --seeds A,B,.. runs exactly those scene seeds (in that order; N = their count) instead of
SEED_START..SEED_START+N-1; --record K [--record-out FILE] (FILE default OUT) writes every failed episode (the first 50
in seed order) and the first K episodes to FILE as data/ep_<seed>: actions (T,14) = the program's own commands
(cmd_action), step_index (T,), obs/<camera> JPEG frames (head_camera, left_camera, right_camera, front_camera; what
`fx video --check` shows), attrs seed, success, step_names, perturbations.
Collects and checks always print `perturbed episodes completed P/Q` (robosuite_common/perturb.py episodes_line):
Q = episodes in which a perturbation acted (a hand push ran on an arm, or an object was moved), P = those that
succeeded; episodes drawn for a perturbation whose step never came are reported after it.
PROGRAM_DIR may instead hold <task>.py, an edited copy of RoboTwin's envs/<task>.py (scripted privileged code). Unperturbed,
noise-free collection then runs RoboTwin's two-pass procedure (plan, then replay the saved joint paths while
recording), as script/collect_data.py does; with --perturb or --action-noise it runs in one pass, so every later
move() is planned from the perturbed state.
Only successful episodes are kept.

Outputs
  OUT.hdf5                data/demo_i/{actions, commanded, states, obs/<key>, step_index, perturbed}
                          attrs num_samples, seed, perturbations (JSON), step_names (JSON); data attr env_args.
                          actions = next measured joint state (RoboTwin's label), except the privileged code's commanded
                          target on pushed or noised steps; commanded = clean targets
  OUT_native/episodes/seed<S>.hdf5   the same episodes in RoboTwin's own file layout (+ cmd_action, step_index,
                          perturbed, noised, sim_state); what the RoboTwin policies train on (prepare_native.py,
                          prepare_pi05.py)
Prints attempts / kept at the end.
```

## GaP on this benchmark

- Each graph talks to the robot only through the RoboTwin GaP connector of sim_adapters: robot tools that
  are RoboTwin's own privileged code motion API (`robot.go_to_pose`, `robot.move_arms` (both arms in one motion),
  `robot.plan_to_pose`, `robot.move_to_joints`, `robot.open_gripper` / `robot.close_gripper` / `robot.set_grip`,
  `robot.wait_steps`, getters) and `robot.get_observation` (cameras: RGB, metric depth, intrinsics, camera pose; joints
  and end poses). The graph may read the cameras and also the simulator's state through the read-only `sim.*` tools.
  A pose target is planned by RoboTwin's CuRobo planner and executed by the joint drives exactly as RoboTwin's privileged code
  move; the frames RoboTwin records during those motions are what a demonstration stores (next measured joint state =
  the action label; on pushed steps the privileged code's commanded target).
- A privileged code folder for this benchmark holds one program per task, in a folder named after the task (each a GaP
  graph folder with `workflow/workflow.json` + `gap_program.json`, or an edited copy `<task>.py` of RoboTwin's privileged code). `fx collect
  CODE N DATA` collects from every task folder present: N demos split evenly over those tasks (or in proportion to
  the weights of an optional `counts.json` `{"<task>": weight}` in the privileged code folder), each task from its own fresh
  scenes; a folder with only `turn_switch/` collects N demos of turn_switch. `fx code-check CODE --n N` likewise.
  Perturbation specs name a graph step (`<subgraph>.<node>`); a spec whose step a task's graph does not have does not
  fire in that task, so perturb one task (or tasks with the same step names) per collect.
- Per task, `reference/gap/<task>/REPORT.md` is the report of the graph's author (results, how the graph works,
  remaining failure modes). An episode fails if the graph records more frames than the task's evaluation step limit.
- Before a collect can be trained on, each kept demo gets RoboTwin's generated instructions (automatic, `prepare`:
  the task's episode info from its privileged code code on the same seed, then RoboTwin's instruction generator), so the data
  look exactly like RoboTwin's own data to the training.
