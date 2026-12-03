# Scripted privileged code (`program.py` in a privileged code folder)

```
Demo collection from scripted privileged code (CODE_DIR/program.py)
for robosuite-family tasks.

Privileged code interface (an agent writes this; the initial privileged code of robomimic has none, see its README):

    # CODE_DIR/program.py
    def make_program(env):             # env: benchmarks.robosuite_common.rsenv.Env (has .privileged(), .env)
        return Program(...)
    class Program:
        step_names: list[str]          # names of the privileged code's steps, in program order
        step_name: str                 # the step currently running (read after every act())
        step_object: str | None        # optional: object the current step manipulates (object pushes; without it,
                                       # the free body nearest to the hand is moved)
        def reset(self, obs): ...
        def act(self, obs) -> np.ndarray     # clean command (dataset action space)
        def done(self) -> bool               # optional: the privileged code has finished

Episode i uses scene seed SEED_START + i. Only successful episodes are written (robomimic HDF5 layout plus
step_index, step_names, perturbed, attr perturbations, attr seed).
```

`Env` is the benchmark's environment (`reset(seed)`, `step(action)`, `success()`, `privileged()` = a dict of object poses from the simulator, `.env` = the raw robosuite env). Privileged code must name its steps (`step_names`, `step_name`): `--perturb` and the failure analysis use them.

## Helpers: `reference/program_utils.py`

Optional, task-agnostic helpers (no task poses or steps): `configure(env)` reads each arm's controller from the live environment; `move_to(obs, pos, quat=None, arm=0)` gives the arm action that moves the hand toward a world-frame target; `hold`, `gripper_open`/`gripper_close`, `action(...)` builds the full action, `reached(obs, pos, pos_tol, quat, rot_tol)`, quaternion conversions, and `Waypoints`, a runner of named steps that sets `step_name`. To use it, copy it into your privileged code folder (the folder is on the import path) and `import program_utils`.

## This task's environment

### mimicgen/coffee_d1

Generated from the real environment (`Coffee_D1`, robosuite 1.4.1, scene seed 3000000); positions are that scene's.

**Controller** (read live by `program_utils.configure(env)`; `move_to` inverts exactly this mapping):

| arm | controller | arm numbers | input range | output per step (m, m, m, rad, rad, rad) | delta frame | rotation | gripper | control rate |
|---|---|---|---|---|---|---|---|---|
| robot0 | OperationalSpaceController (OSC_POSE, delta) | 0–5 | [-1, 1] | ±[0.05, 0.05, 0.05, 0.5, 0.5, 0.5] | world | axis-angle | PandaGripper: +1 closes, -1 opens (index 6) | 20 Hz |

**`env.privileged()`**: every non-robot body, `{name: {"pos": [x, y, z], "quat_wxyz": [w, x, y, z]}}`, WORLD frame, metres, quaternions (w, x, y, z) (`program_utils.wxyz_to_xyzw` converts; `program_utils.object_pose(env, name)` returns (pos, quat xyzw)). Bodies named `*_eef_target` are invisible markers parked at z = -1; bodies at (10, 10, 10) are parked unused objects; `fixed_mount*` and `table*` are static.

| key (body) | pos (m, world) | quat_wxyz |
|---|---|---|
| `table` | [0.0, 0.0, 0.775] | [1.0, 0.0, 0.0, 0.0] |
| `coffee_pod_main` | [-0.018, 0.176, 0.823] | [1.0, 0.0, 0.0, 0.0] |
| `coffee_machine_root` | [0.118, -0.164, 0.911] | [0.982, 0.0, 0.0, -0.19] |
| `coffee_machine_body_main` | [0.099, -0.211, 0.911] | [0.19, 0.0, 0.0, 0.982] |
| `coffee_machine_lid_main` | [0.132, -0.128, 1.055] | [0.491, 0.85, -0.165, -0.095] |
| `coffee_machine_base_main` | [0.155, -0.071, 0.805] | [0.19, 0.0, 0.0, 0.982] |
| `coffee_machine_pod_holder_holder_main` | [0.142, -0.105, 0.997] | [0.982, 0.0, 0.0, -0.19] |
| `coffee_machine_pod_holder_root` | [0.158, -0.066, 0.974] | [0.982, 0.0, 0.0, -0.19] |
| `coffee_machine_pod_holder_cup_body_root` | [0.158, -0.066, 0.974] | [0.982, 0.0, 0.0, -0.19] |
| `coffee_machine_pod_holder_cup_base_main` | [0.158, -0.066, 0.953] | [0.982, 0.0, 0.0, -0.19] |
| `coffee_machine_cupppp_root` | [0.158, -0.066, 0.835] | [0.559, 0.0, 0.0, -0.829] |
| `coffee_machine_cupppp_cup_body_root` | [0.158, -0.066, 0.835] | [0.559, 0.0, 0.0, -0.829] |
| `coffee_machine_cupppp_cup_base_main` | [0.158, -0.066, 0.82] | [0.559, 0.0, 0.0, -0.829] |
| `coffee_machine_cupppp_cup_handle_root` | [0.186, -0.077, 0.835] | [0.396, 0.586, 0.396, -0.586] |

**Robot observations** (`obs`, WORLD frame, quaternions (x, y, z, w); `program_utils.eef/move_to/reached` use `robotN_eef_pos` and `robotN_eef_quat`):

| key | shape | value at reset |
|---|---|---|
| `robot0_eef_pos` | [3] | [-0.116, -0.006, 0.997] |
| `robot0_eef_pos_rel_pod` | [3] | [-0.098, -0.182, 0.174] |
| `robot0_eef_pos_rel_pod_holder` | [3] | [-0.277, -0.047, 0.023] |
| `robot0_eef_quat` | [4] | [0.999, 0.005, 0.046, 0.003] |
| `robot0_eef_quat_rel_pod` | [4] | [0.703, 0.71, 0.03, 0.034] |
| `robot0_eef_quat_rel_pod_holder` | [4] | [0.555, 0.831, 0.036, 0.028] |
| `robot0_eef_vel_ang` | [3] | [0.0, 0.0, 0.0] |
| `robot0_eef_vel_lin` | [3] | [0.0, 0.0, 0.0] |
| `robot0_gripper_qpos` | [2] | [0.021, -0.021] |
| `robot0_gripper_qvel` | [2] | [0.0, 0.0] |
| `robot0_joint_pos` | [7] | [0.002, 0.215, -0.015, -2.635, -0.006, 2.942, 0.77] |
| `robot0_joint_pos_cos` | [7] | [1.0, 0.977, 1.0, -0.875, 1.0, -0.98, 0.718] |
| `robot0_joint_pos_sin` | [7] | [0.002, 0.213, -0.015, -0.485, -0.006, 0.199, 0.696] |
| `robot0_joint_vel` | [7] | [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] |

| robot base | body | pos (m, world) | quat_wxyz |
|---|---|---|---|
| robot0 | `robot0_base` | [-0.56, 0.0, 0.912] | [1.0, 0.0, 0.0, 0.0] |

**Action**: 7 numbers; per arm `[dx, dy, dz, dax, day, daz, gripper]`. Values outside the input range are clipped. `obs["object"]` is the task's object-state vector (what low-dim policies see).

`program_utils` checked on this task: 10/10 tests pass (per arm, on 5 scenes: move_to to 10 cm above an object with a turned hand, within 5 mm and 3 degrees; gripper close/open).

