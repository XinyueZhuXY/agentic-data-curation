# GaP graph privileged code (`workflow/` in a privileged code folder)

A privileged code folder holds `workflow/workflow.json` (GaP graph: nodes, subgraphs, edges, conditional edges; format
version 3) and the Python scripts its script nodes run (`workflow/scripts/`). `fx collect` / `fx code-check` run it
with `gap.execute` (graph-as-policy) on the benchmark's own environment, through this robot's GaP connector
(`benchmarks/dexmimicgen/gap_connector.py`): scene seed SEED_START + i, every control step recorded (the action the
connector sends is the demonstration's action), the episode ends at the first successful step or after 400 steps; only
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
  (`agentview`, `robot0_eye_in_right_hand`, `robot0_eye_in_left_hand`, `frontview`, or any camera `robot.list_cameras`
  names; 512x512 by default), RGB, metric depth, intrinsics and the camera pose. The graph may read the cameras and
  also the simulator's state through the read-only `sim.*` tools. Motion tools turn a target into the commands
  described under "This task's environment"; those commands are what a demonstration records. Poses are in the world
  frame.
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
| `sim.get_articulation` | | none in this task |
| `sim.get_scene_state` | | the task's full privileged state (below) |
| `sim.evaluate_condition` | `condition` | `{"value": bool, "detail"}` for `{"flag": <scene key>}`, `{"touching": [arm_id or entity, entity]}`, `{"near": {"a", "b", "max_m"}}`, `{"articulation": {"below"/"above": m}}`, `{"upright": {"name", "max_deg"}}`, `{"success": true}`, combined with `{"all": [...]}`, `{"any": [...]}`, `{"not": c}` |
| `sim.get_success` | | the task's own success check now, and the step count |

Motion backend: absolute world-frame grip-site targets for the GR-1's whole-body mink IK; the connector moves the
commanded target toward the goal by at most 1.2 cm / 0.08 rad per step and waits for the measured hand.

**Entities:** `cup`, `ball`, `bowl` (objects), `pad`, `table` (fixed). **Features:** `cup_rim` (the cup body's pose,
near its rim; `axis`), `bowl_center`, `pad_center`.

### `sim.get_scene_state()` keys for Pouring

`eef` ([right, left] grip-site poses), `cup`, `ball`, `bowl`, `pad` (body poses; the cup is Objaverse `cup_2`, its
body origin near the rim; the bowl `bowl_7` at scale 1.5; the ball has radius 2.5 cm), `cup_tilt_deg` /
`bowl_tilt_deg` (angle of the body's axis from vertical), `ball_in_cup` (the ball within 4 cm of the cup's axis and
0-12 cm below its origin), `ball_cup_along` / `ball_cup_radial` (the ball's position in the cup frame, m),
`ball_in_bowl` (the ball touches the bowl within 10 cm of its centre: the first half of the success check),
`ball_xy_to_bowl`, `bowl_on_pad` (contact), `bowl_xy_to_pad`, `bowl_upright` (the remaining parts), `holding` ([right,
left] dicts: does the hand touch the cup / the bowl), `success` (the task's own check).

## This task's environment

`TwoArmPouring` (DexMimicGen, robosuite 1.5.1, mujoco 3.2.6), built from the released DexMimicGen dataset's `env_args`.
Values below: the real environment at scene seed 3000000.

**Controller**: `WHOLE_BODY_MINK_IK` (robosuite composite controller): every step, mink solves inverse kinematics for
both hands' grip-site targets (absolute world-frame position + axis-angle rotation; posture weights keep the shoulders
near their rest posture) and drives the arm and waist joints with joint-position controllers; each Fourier hand takes
six joint-position targets in radians, mapped to its 11 joints (fingers: 2 joints each; thumb bend: 2; thumb yaw: 1).
Action layout: `[right pos(3), right axis-angle(3), left pos(3), left axis-angle(3), right hand(6), left hand(6)]`. 20
Hz. At reset the ball is placed 20 cm above the cup and drops into it within about 10 steps. Large jumps between
consecutive targets make the IK move fast; the connector limits the target's change per step.

**Bodies** at this reset (`sim.get_object_pose` takes their names; every non-robot body, world frame, quaternions w,
x, y, z):
| key (body) | pos (m, world) | quat_wxyz |
|---|---|---|
| `table` | [0.0, 0.0, 0.875] | [1.0, 0.0, 0.0, 0.0] |
| `mobilebase0_support` | [-0.55, 0.0, 0.95] | [1.0, 0.0, 0.0, 0.0] |
| `pad_main` | [-0.1, -0.35, 0.911] | [1.0, 0.0, 0.0, 0.0] |
| `cup_main` | [-0.09, 0.123, 0.958] | [1.0, 0.0, 0.0, 0.0] |
| `ball_obj_main` | [-0.09, 0.123, 1.158] | [1.0, 0.0, 0.0, 0.0] |
| `bowl_main` | [-0.13, -0.108, 0.933] | [1.0, 0.0, 0.0, 0.0] |

**Robot observations** (`obs`, world frame, quaternions x, y, z, w):
| key | shape | value |
|---|---|---|
| `robot0_base_pos` | [3] | [-0.55, 0.0, 0.95] |
| `robot0_base_quat` | [4] | [0.0, 0.0, 0.0, 1.0] |
| `robot0_base_to_left_eef_pos` | [3] | [0.241, 0.245, 0.174] |
| `robot0_base_to_left_eef_quat` | [4] | [-0.488, -0.542, 0.444, 0.521] |
| `robot0_base_to_left_eef_quat_site` | [4] | [0.509, -0.553, 0.476, 0.456] |
| `robot0_base_to_right_eef_pos` | [3] | [0.241, 0.245, 0.174] |
| `robot0_base_to_right_eef_quat` | [4] | [-0.488, -0.542, 0.444, 0.521] |
| `robot0_base_to_right_eef_quat_site` | [4] | [0.509, -0.553, 0.476, 0.456] |
| `robot0_joint_pos` | [20] | ... |
| `robot0_joint_pos_cos` | [20] | ... |
| `robot0_joint_pos_sin` | [20] | ... |
| `robot0_joint_vel` | [20] | ... |
| `robot0_left_eef_pos` | [3] | [-0.309, 0.245, 1.124] |
| `robot0_left_eef_quat` | [4] | [-0.488, -0.542, 0.444, 0.521] |
| `robot0_left_eef_quat_site` | [4] | [0.509, -0.553, 0.476, 0.456] |
| `robot0_left_gripper_qpos` | [11] | [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] |
| `robot0_left_gripper_qvel` | [11] | [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] |
| `robot0_right_eef_pos` | [3] | [-0.314, -0.261, 1.1] |
| `robot0_right_eef_quat` | [4] | [-0.484, 0.521, 0.485, -0.51] |
| `robot0_right_eef_quat_site` | [4] | [-0.515, 0.516, 0.479, 0.489] |
| `robot0_right_gripper_qpos` | [11] | [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] |
| `robot0_right_gripper_qvel` | [11] | [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] |

**Robot** robot0: LeggedRobot GR1FixedLowerBody, base `robot0_base` at [-0.55, 0.0, 0.95], grippers
['FourierRightHand', 'FourierLeftHand']

**`sim.get_scene_state()`** at this reset:
- `eef`: [right, left] poses, positions [[-0.314, -0.261, 1.1], [-0.309, 0.245, 1.124]]
- `cup`: pose, position [-0.09, 0.123, 0.958]
- `ball`: pose, position [-0.09, 0.123, 1.158]
- `bowl`: pose, position [-0.13, -0.108, 0.933]
- `pad`: pose, position [-0.1, -0.35, 0.911]
- `cup_tilt_deg`: 0.0
- `bowl_tilt_deg`: 0.0
- `ball_in_cup`: False
- `ball_cup_along`: 0.2
- `ball_cup_radial`: 0.0
- `ball_in_bowl`: False
- `ball_xy_to_bowl`: 0.234
- `bowl_on_pad`: False
- `bowl_xy_to_pad`: 0.244
- `bowl_upright`: True
- `holding`: [{'cup': False, 'bowl': False}, {'cup': False, 'bowl': False}]
- `success`: False
