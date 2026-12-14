# GaP graph privileged code (`workflow/` in a privileged code folder)

A privileged code folder holds `workflow/workflow.json` (GaP graph: nodes, subgraphs, edges, conditional edges; format
version 3) and the Python scripts its script nodes run (`workflow/scripts/`). `fx collect` / `fx code-check` run it
with `gap.execute` (graph-as-policy) on the benchmark's own environment, through this robot's GaP connector
(`benchmarks/dexmimicgen/gap_connector.py`): scene seed SEED_START + i, every control step recorded (the action the
connector sends is the demonstration's action), the episode ends at the first successful step or after 550 steps; only
successful episodes are written. **Privileged code steps are the graph's nodes** (`step_names` = node ids
`<subgraph>.<node>` in the order they first ran, `step_index` per step): `--perturb STEP:...` matches a node id, a
node name or a subgraph name, and the failure analysis splits runs by them.

Node types: `tool` (calls one connector tool with its `inputs`), `script` (runs `run(ctx, **inputs) -> dict` of a
file in `workflow/scripts/`; `ctx.tool(name, **kwargs)` calls a tool), `subgraph` (`ref` to an entry of `subgraphs`,
with its own `nodes`, `edges`, `inputs`, `outputs`, `exit`, `on_error`), `noop`, `end`. Inputs reference other nodes'
outputs with `{"$ref": "node.field"}` and a subgraph's inputs with `{"$ref": "in.name"}`; `conditional_edges` route on
a node's output field. `privileged_code/base/` is a complete example.

## GaP on this task

- The graph talks to the robot only through this robot's GaP connector (`benchmarks/dexmimicgen/gap_connector.py`):
  the robot tools and the read-only `sim.*` tools in the table below, and the tools of its skill registry.
  `robot.get_observation(cameras=...)` and `robot.get_camera_frame` give the robot's state and, per camera
  (`agentview`, `robot0_eye_in_hand`, `robot1_eye_in_hand`, `frontview`, or any camera `robot.list_cameras` names;
  512x512 by default), RGB, metric depth, intrinsics and the camera pose. The graph may read the cameras and also the
  simulator's state through the read-only `sim.*` tools. Motion tools turn a target into the commands described under
  "This task's environment"; those commands are what a demonstration records. Poses are in the world frame.
- `privileged_code/base/README.md` describes the initial privileged code.
- A privileged code folder with `workflow/workflow.json` is run as a graph. Graph privileged code runs on the GPU
  machine (`fx collect`, `fx code-check`).

## This robot's connector tools

Poses are world-frame GaP `Se3Pose` dicts (`{"position": {x, y, z}, "rotation": {w, x, y, z}}`) of the hands' grip
sites. `arm_id`: 0 = right hand, 1 = left hand. Every robot tool that moves steps the simulator (the camera tools only
read it); every `sim.*` tool only reads it.

| tool | arguments | returns / does |
|---|---|---|
| `robot.get_ee_pose` | `arm_id` | `{"pose"}`: the hand's grip-site pose |
| `robot.get_observation` | `cameras=None, width=512, height=512` | both hands' poses and current hand commands, the step count; `cameras="all"` or a list of camera names adds `cameras`, one frame per camera as `robot.get_camera_frame` returns it |
| `robot.go_to_pose` | `pose, arm_id=0, max_steps=150, pos_tol=0.01, rot_tol=0.1, raise_on_fail=False` | moves one hand (the other holds its goal); `{reached, pos_err_m, rot_err_rad, steps}`; with `raise_on_fail` a miss raises a ToolError |
| `robot.go_to_poses` | `poses={"0": pose, "1": pose}, max_steps, pos_tol, rot_tol` | both hands at once |
| `robot.move_linear` | `direction, distance, arm_id=0, speed=0.006, stop_when=None, max_steps=200` | moves a hand along a world direction at `speed` m per step (pull, push, lift, lower); `stop_when` = a condition (below) that ends it early |
| `robot.set_goal` | `pose, arm_id` | sets a hand's goal without waiting: it moves during the steps of the following tools (e.g. lift one hand while the other pulls) |
| `robot.set_hand` | `shape="open", closure=1.0, arm_id=0, settle_steps=15, joints=None` | a named hand shape (`open`, `power`, `wrap`, `pinch`, `hook`) scaled by `closure` in [0, 1], or six joint targets in radians `[pinky, ring, middle, index, thumb_bend, thumb_rotation]`; holds the arms for `settle_steps` |
| `robot.open_gripper` | `arm_id=0, settle_steps=15` | opens the hand |
| `robot.close_gripper` | `arm_id=0, settle_steps=15, shape="power", fraction=0.0` | closes the hand into `shape`; `fraction` = remaining opening (1 open, 0 closed), the GaP gripper convention |
| `robot.wait` | `steps=10` | holds the current goals and hand commands |
| `robot.describe_hand` | `arm_id` | the joint order, the named shapes' joint values, the motion backend |
| `robot.list_cameras` | | the scene's cameras: name, vertical field of view, pose; the largest image size |
| `robot.get_camera_frame` | `camera_name, width=512, height=512, depth=True, segmentation=False` | one camera now: `rgb` (uint8 HxWx3, row 0 = top), `depth` (float32 HxW, metres along the optical axis), `intrinsics` (3x3 K), `pose` (camera-to-world, OpenCV axes: x right, y down, z forward); `segmentation=True` adds per-pixel body ids (-1 = background) and `segmentation_bodies` (id -> MuJoCo body name). Rendered from the simulator's state without noise; it does not step the simulator |
| `robot.get_camera_pose` | `camera_name` | `{"pose"}`: the camera's world pose (OpenCV axes) |
| `sim.list_objects` | | the task's entities (name, kind, body, movable, position) and named features |
| `sim.get_object_pose` | `object_name` | an entity's body pose (entities below, or any MuJoCo body name) |
| `sim.get_object_obb` | `object_name` | oriented box of its collision geometry (body frame, half extents) |
| `sim.get_feature` | `feature_name` | a named feature (below) |
| `sim.get_articulation` | `articulation_name="drawer"` | the drawer's slide joint: position (m), limits, closed/open values, opening direction, progress |
| `sim.get_scene_state` | | the task's full privileged state (below) |
| `sim.evaluate_condition` | `condition` | `{"value": bool, "detail"}` for `{"flag": <scene key>}`, `{"touching": [arm_id or entity, entity]}`, `{"near": {"a", "b", "max_m"}}`, `{"articulation": {"below"/"above": m}}`, `{"upright": {"name", "max_deg"}}`, `{"success": true}`, combined with `{"all": [...]}`, `{"any": [...]}`, `{"not": c}` |
| `sim.get_success` | | the task's own success check now, and the step count |

Motion backend: each Panda arm's OSC_POSE delta controller; the connector closes the loop on the measured grip site
every step (at most 5 cm / 0.5 rad per step).

**Entities:** `mug` (object), `drawer` (the sliding drawer, articulation), `cabinet` (fixed), `table`. **Features:**
`drawer_handle` (pose at the bar's centre, `axis`, `half_length_m` 0.117, `radius_m` 0.01, `open_direction`),
`drawer_floor` (pose at the centre of the drawer floor's top, `inner_half_extents_xy_m`).

### `sim.get_scene_state()` keys for Drawer Cleanup

`eef` ([right, left] grip-site poses), `drawer_q` (drawer slide joint, m: 0 closed, opens towards negative values;
range -1..0), `drawer_q_open` (-0.20: the value at which the DexMimicGen demonstrations count the drawer as open),
`drawer_link` (the sliding drawer's pose), `drawer_cabinet` (the fixed cabinet), `handle_center` (centre of the handle
bar, world), `handle_axis` (bar direction), `handle_half_length` (0.117 m; bar radius 1 cm, 3 cm in front of the drawer
face), `pull_dir` (world direction that opens the drawer), `drawer_inside` (centre of the drawer floor's top surface),
`drawer_inner_half` (inner half extents along the drawer link's x / y, m), `mug` (mug body pose; the mug is Objaverse
`mug_1` at scale 1.5, with a handle), `mug_upright_deg`, `mug_in_drawer` (the mug touches the drawer floor: half of the
success check), `mug_lifted` (> 10 cm above the table), `drawer_closed` (the other half: `drawer_q` > -0.01),
`hand_on_drawer` / `hand_on_mug` ([right, left] contacts), `success` (the task's own check).

## This task's environment

`TwoArmDrawerCleanup` (DexMimicGen, robosuite 1.5.1, mujoco 3.2.6), built from the released DexMimicGen dataset's
`env_args`. Values below: the real environment at scene seed 3000000.

**Controller**: each arm has an OSC_POSE controller (delta, robot base frame, input [-1, 1] -> output ±[0.05, 0.05,
0.05, 0.5, 0.5, 0.5] m / rad per step, rotation as axis-angle; values outside [-1, 1] are clipped); each Inspire hand
takes six joint-position targets in radians, mapped to its 12 joints (fingers: 2 joints each; thumb bend: 3; thumb
rotation: 1). Action layout: `[robot0 dpos(3), drot(3), hand(6), robot1 dpos(3), drot(3), hand(6)]`. 20 Hz. Both robot
bases face +x and are not rotated, so their base frames are the world frame shifted.

**Bodies** at this reset (`sim.get_object_pose` takes their names; every non-robot body, world frame, quaternions w,
x, y, z):
| key (body) | pos (m, world) | quat_wxyz |
|---|---|---|
| `table` | [0.0, 0.0, 0.675] | [1.0, 0.0, 0.0, 0.0] |
| `DrawerObject_main` | [0.1, -0.15, 0.705] | [0.707, 0.0, 0.0, -0.707] |
| `DrawerObject_base` | [0.1, -0.15, 0.705] | [0.707, 0.0, 0.0, -0.707] |
| `DrawerObject_drawer_link` | [0.09, -0.15, 0.845] | [0.707, 0.0, 0.0, -0.707] |
| `cleanup_object_main` | [-0.269, 0.23, 0.778] | [-0.711, 0.0, 0.0, 0.704] |

**Robot observations** (`obs`, world frame, quaternions x, y, z, w):
| key | shape | value |
|---|---|---|
| `robot0_eef_pos` | [3] | [-0.475, -0.255, 1.094] |
| `robot0_eef_quat` | [4] | [0.999, 0.005, 0.046, 0.003] |
| `robot0_eef_quat_site` | [4] | [-0.036, 0.708, 0.704, 0.029] |
| `robot0_gripper_qpos` | [12] | [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] |
| `robot0_gripper_qvel` | [12] | [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] |
| `robot0_joint_pos` | [7] | [0.002, 0.215, -0.015, -2.635, -0.006, 2.942, 0.77] |
| `robot0_joint_pos_cos` | [7] | [1.0, 0.977, 1.0, -0.875, 1.0, -0.98, 0.718] |
| `robot0_joint_pos_sin` | [7] | [0.002, 0.213, -0.015, -0.485, -0.006, 0.199, 0.696] |
| `robot0_joint_vel` | [7] | [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] |
| `robot1_eef_pos` | [3] | [-0.46, 0.275, 1.12] |
| `robot1_eef_quat` | [4] | [0.996, 0.017, 0.082, -0.005] |
| `robot1_eef_quat_site` | [4] | [0.708, -0.046, 0.07, 0.701] |
| `robot1_gripper_qpos` | [12] | [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] |
| `robot1_gripper_qvel` | [12] | [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] |
| `robot1_joint_pos` | [7] | [0.026, 0.174, 0.028, -2.613, -0.009, 2.953, 0.814] |
| `robot1_joint_pos_cos` | [7] | [1.0, 0.985, 1.0, -0.864, 1.0, -0.982, 0.687] |
| `robot1_joint_pos_sin` | [7] | [0.026, 0.173, 0.028, -0.504, -0.009, 0.188, 0.727] |
| `robot1_joint_vel` | [7] | [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] |

**Robots**
robot0: FixedBaseRobot PandaDexRH, base `robot0_base` at [-0.91, -0.25, 0.912], grippers ['InspireRightHand']
robot1: FixedBaseRobot PandaDexLH, base `robot1_base` at [-0.91, 0.25, 0.912], grippers ['InspireLeftHand']

**`sim.get_scene_state()`** at this reset:
- `eef`: [right, left] poses, positions [[-0.475, -0.255, 1.094], [-0.46, 0.275, 1.12]]
- `drawer_q`: 0.0
- `drawer_q_open`: -0.2
- `drawer_link`: pose, position [0.09, -0.15, 0.845]
- `drawer_cabinet`: pose, position [0.1, -0.15, 0.705]
- `handle_center`: [-0.13, -0.15, 0.875]
- `handle_axis`: [0.0, -1.0, -0.0]
- `handle_half_length`: 0.117
- `pull_dir`: [-1.0, -0.0, -0.0]
- `drawer_inside`: [0.09, -0.15, 0.765]
- `drawer_inner_half`: [0.17, 0.15]
- `mug`: pose, position [-0.269, 0.23, 0.778]
- `mug_upright_deg`: 0.0
- `mug_in_drawer`: False
- `mug_lifted`: False
- `drawer_closed`: True
- `hand_on_drawer`: [False, False]
- `hand_on_mug`: [False, False]
- `success`: False
