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

### mimicgen/kitchen_d1

Generated from the real environment (`Kitchen_D1`, robosuite 1.4.1, scene seed 3000000); positions are that scene's.

**Controller** (read live by `program_utils.configure(env)`; `move_to` inverts exactly this mapping):

| arm | controller | arm numbers | input range | output per step (m, m, m, rad, rad, rad) | delta frame | rotation | gripper | control rate |
|---|---|---|---|---|---|---|---|---|
| robot0 | OperationalSpaceController (OSC_POSE, delta) | 0–5 | [-1, 1] | ±[0.05, 0.05, 0.05, 0.5, 0.5, 0.5] | world | axis-angle | PandaGripper: +1 closes, -1 opens (index 6) | 20 Hz |

**`env.privileged()`**: every non-robot body, `{name: {"pos": [x, y, z], "quat_wxyz": [w, x, y, z]}}`, WORLD frame, metres, quaternions (w, x, y, z) (`program_utils.wxyz_to_xyzw` converts; `program_utils.object_pose(env, name)` returns (pos, quat xyzw)). Bodies named `*_eef_target` are invisible markers parked at z = -1; bodies at (10, 10, 10) are parked unused objects; `fixed_mount*` and `table*` are static.

| key (body) | pos (m, world) | quat_wxyz |
|---|---|---|
| `table` | [-0.2, 0.0, 0.875] | [1.0, 0.0, 0.0, 0.0] |
| `cube_bread_main` | [-0.28, -0.228, 0.93] | [0.977, 0.0, 0.0, 0.215] |
| `PotObject_root` | [-0.099, -0.178, 0.91] | [0.991, 0.0, 0.0, 0.131] |
| `Stove1_main` | [-0.049, 0.119, 0.895] | [1.0, 0.0, 0.0, 0.0] |
| `Stove1_base` | [-0.049, 0.119, 0.895] | [1.0, 0.0, 0.0, 0.0] |
| `Stove1_burner` | [-0.049, 0.119, 0.895] | [1.0, 0.0, 0.0, 0.0] |
| `Button1_main` | [-0.309, 0.138, 0.895] | [0.0, 0.0, 0.0, 1.0] |
| `Button1_base` | [-0.309, 0.138, 0.895] | [0.0, 0.0, 0.0, 1.0] |
| `Button1_switch` | [-0.309, 0.147, 0.896] | [0.0, -0.0, -0.149, 0.989] |
| `ServingRegionRed_main` | [0.145, -0.101, 0.878] | [1.0, 0.0, 0.0, 0.0] |
| `ServingRegionRed_base` | [0.145, -0.101, 0.878] | [1.0, 0.0, 0.0, 0.0] |

**Robot observations** (`obs`, WORLD frame, quaternions (x, y, z, w); `program_utils.eef/move_to/reached` use `robotN_eef_pos` and `robotN_eef_quat`):

| key | shape | value at reset |
|---|---|---|
| `robot0_contact` | [] | 1.0 |
| `robot0_eef_force_norm` | [] | 3.908 |
| `robot0_eef_pos` | [3] | [-0.208, 0.014, 1.019] |
| `robot0_eef_quat` | [4] | [0.998, 0.015, 0.067, -0.002] |
| `robot0_eef_vel_ang` | [3] | [0.0, 0.0, 0.0] |
| `robot0_eef_vel_lin` | [3] | [0.0, 0.0, 0.0] |
| `robot0_gripper_qpos` | [2] | [0.021, -0.021] |
| `robot0_gripper_qvel` | [2] | [0.0, 0.0] |
| `robot0_joint_pos` | [7] | [0.001, 0.162, 0.027, -2.64, -0.014, 2.937, 0.797] |
| `robot0_joint_pos_cos` | [7] | [1.0, 0.987, 1.0, -0.877, 1.0, -0.979, 0.699] |
| `robot0_joint_pos_sin` | [7] | [0.001, 0.161, 0.027, -0.481, -0.014, 0.203, 0.716] |
| `robot0_joint_vel` | [7] | [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] |

| robot base | body | pos (m, world) | quat_wxyz |
|---|---|---|---|
| robot0 | `robot0_base` | [-0.66, 0.0, 0.912] | [1.0, 0.0, 0.0, 0.0] |

**Action**: 7 numbers; per arm `[dx, dy, dz, dax, day, daz, gripper]`. Values outside the input range are clipped. `obs["object"]` is the task's object-state vector (what low-dim policies see).

`program_utils` checked on this task: 10/10 tests pass (per arm, on 5 scenes: move_to to 10 cm above an object with a turned hand, within 5 mm and 3 degrees; gripper close/open).

