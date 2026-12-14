# GaP graph privileged code (`workflow/` in a privileged code folder)

A privileged code folder holds `workflow/workflow.json` (GaP graph: nodes, subgraphs, edges, conditional edges; format
version 3) and the Python scripts its script nodes run (`workflow/scripts/`). `fx collect` / `fx code-check` run it
with `gap.execute` (graph-as-policy) on the benchmark's own environment, through this robot's GaP connector
(`benchmarks/robocasa_kitchen/gap_connector.py`): scene seed SEED_START + i, every control step recorded (the action
the connector sends is the demonstration's action), the episode ends at the first successful step or after 700 steps;
only successful episodes are written. **Privileged code steps are the graph's nodes** (`step_names` = node ids
`<subgraph>.<node>` in the order they first ran, `step_index` per step): `--perturb STEP:...` matches a node id, a
node name or a subgraph name, and the failure analysis splits runs by them.

Node types: `tool` (calls one connector tool with its `inputs`), `script` (runs `run(ctx, **inputs) -> dict` of a
file in `workflow/scripts/`; `ctx.tool(name, **kwargs)` calls a tool), `subgraph` (`ref` to an entry of `subgraphs`,
with its own `nodes`, `edges`, `inputs`, `outputs`, `exit`, `on_error`), `noop`, `end`. Inputs reference other nodes'
outputs with `{"$ref": "node.field"}` and a subgraph's inputs with `{"$ref": "in.name"}`; `conditional_edges` route on
a node's output field. `privileged_code/base/` is a complete example.

## GaP on this task

- The graph talks to the robot only through this robot's GaP connector
  (`benchmarks/robocasa_kitchen/gap_connector.py`): the robot tools and the read-only `sim.*` tools in the table
  below, and the tools of its skill registry. `robot.get_observation(cameras=...)` and `robot.get_camera_frame` give
  the robot's state and, per camera (`robot0_agentview_left`, `robot0_agentview_right`, `robot0_eye_in_hand`, or any
  camera `robot.list_cameras` names; 512x512 by default), RGB, metric depth, intrinsics and the camera pose. The graph
  may read the cameras and also the simulator's state through the read-only `sim.*` tools. Motion tools turn a target
  into the commands described under "This task's environment"; those commands are what a demonstration records. Poses
  are in the world frame.
- `privileged_code/base/README.md` describes the initial privileged code.
- A privileged code folder with `workflow/workflow.json` is run as a graph. Graph privileged code runs on the GPU
  machine (`fx collect`, `fx code-check`).

## This robot's connector tools

Poses are world-frame GaP `Se3Pose` dicts (`{"position": {x, y, z}, "rotation": {w, x, y, z}}`) of the gripper's
grip site (between the finger pads). There is one arm (`arm_id` is accepted and has no effect). Every robot tool that
moves steps the simulator (the camera tools only read it); every `sim.*` tool only reads it.

| tool | arguments | returns / does |
|---|---|---|
| `robot.get_ee_pose` | | `{"pose"}`: the grip-site pose |
| `robot.get_observation` | `cameras=None, width=512, height=512` | grip-site pose, gripper command, finger opening (m), `grasped`, base pose and `base_xy_yaw`, the step count; `cameras="all"` or a list of camera names adds `cameras`, one frame per camera as `robot.get_camera_frame` returns it |
| `robot.go_to_pose` | `pose, max_steps=150, pos_tol=0.01, rot_tol=0.1, max_speed=1.0, raise_on_fail=False` | moves the grip site to a world pose, closed loop; `max_speed` in (0, 1] scales the per-step command (1 = 5 cm / 0.5 rad per step); `{reached, pos_err_m, rot_err_rad, steps}`; with `raise_on_fail` a miss raises a ToolError |
| `robot.move_linear` | `direction, distance, speed=0.006, stop_when=None, max_steps=200` | moves the grip-site goal along a world direction at `speed` m per step (lift, lower, push); `stop_when` = a condition (below) that ends it early |
| `robot.set_goal` | `pose` | sets the grip-site goal without waiting: it moves during the steps of the following tools |
| `robot.open_gripper` | `settle_steps=10` | opens the gripper (command -1), holding the arm's goal; returns the finger opening and `grasped` |
| `robot.close_gripper` | `settle_steps=15, fraction=0.0` | closes the gripper (command +1; the fingers stop on the object), holding the arm's goal; returns `{gripper_width_m, grasped}` (`grasped` = both finger pads touch the target object) |
| `robot.set_gripper` | `command, settle_steps=1` | a raw gripper command in [-1 open, 1 close] |
| `robot.wait` | `steps=10` | holds the current goal and gripper command |
| `robot.get_base_pose` | | the mobile base's world pose, its `x`, `y`, `yaw` (rad; the direction the robot faces) and the base / torso joint positions |
| `robot.move_base` | `x=None, y=None, yaw=None` or `forward=0, side=0, turn=0`; `max_steps=200, pos_tol=0.01, yaw_tol=0.02, speed=1.0` | drives the mobile base to a world pose (x, y in m, yaw in rad; any left out keeps its value) or by an offset in its own frame (`forward` along its heading, `side` to its left, `turn` counter-clockwise), closed loop on the base pose; the arm rides along (its goal is re-anchored on the achieved grip-site pose at the end); `{reached, pos_err_m, yaw_err_rad, steps, blocked, blocked_by, base_xy_yaw}`. It stops early when something blocks the base (`blocked_by`: the bodies the robot touches) |
| `robot.describe_robot` | | the action layout, the arm's control frame and scales |
| `robot.list_cameras` | | the scene's cameras: name, vertical field of view, pose; the largest image size |
| `robot.get_camera_frame` | `camera_name, width=512, height=512, depth=True, segmentation=False` | one camera now: `rgb` (uint8 HxWx3, row 0 = top), `depth` (float32 HxW, metres along the optical axis), `intrinsics` (3x3 K), `pose` (camera-to-world, OpenCV axes: x right, y down, z forward); `segmentation=True` adds per-pixel body ids (-1 = background) and `segmentation_bodies` (id -> MuJoCo body name). Rendered from the simulator's state without noise; it does not step the simulator |
| `robot.get_camera_pose` | `camera_name` | `{"pose"}`: the camera's world pose (OpenCV axes) |
| `sim.list_objects` | | the task's entities (name, kind, body, movable, position), named features, the target's category and model |
| `sim.get_object_pose` | `object_name` | an entity's body pose (entities below, or any MuJoCo body name) |
| `sim.get_object_obb` | `object_name` | oriented box of its collision geometry (body frame, half extents) and its world axis-aligned box |
| `sim.get_feature` | `feature_name` | a named feature (below) |
| `sim.get_scene_state` | | the task's full privileged state (below) |
| `sim.get_contacts` | | the robot's active contacts: `[{robot_body, other_body, dist}]` |
| `sim.evaluate_condition` | `condition` | `{"value": bool, "detail"}` for `{"grasped": true}`, `{"touching": [a, b]}` (`a`, `b`: `"gripper"`, `"robot"` or an entity), `{"near": {"a", "b", "max_m"}}` (`"gripper"` = the grip site), `{"above": {"name", "by_m"}}` (the entity's lowest point more than `by_m` above the counter top; or `"z"`: above that height), `{"in_sink": true}` (the target's centre inside the basin), `{"upright": {"name", "max_deg"}}`, `{"flag": <scene key>}`, `{"success": true}`, combined with `{"all": [...]}`, `{"any": [...]}`, `{"not": c}` |
| `sim.get_success` | | the task's own success check now, and the step count |
| `sim.get_articulation` | | none in this task |

Motion backend: the arm's OSC_POSE delta controller. Its deltas are expressed in the arm-base frame (site
`robot0_right_center`, which turns with the mobile base); the connector converts the world-frame goal into that frame
and closes the loop on the measured grip site every step (at most 5 cm / 0.5 rad per step). While the base moves
(`robot.move_base`) the action's mode number is +1 (base mode: the arm's goal follows the base) and the arm numbers
are 0; otherwise the mode is -1 and the base numbers are 0. The torso is not commanded (0 = hold).

**Entities:** `obj` (the target: an apple), `distr_counter` (a distractor object on the counter), `distr_sink` (a
distractor object in the sink), `sink`, `counter` (fixed fixtures). **Features:** `sink_basin` (pose at the centre of
the basin's interior box, `half_extents_m` along its axes, `top_z` (the rim), `bottom_z`), `counter_top` (`z` of the
counter top, its box), `obj_box` (the target's world axis-aligned box: `center`, `half_extents_m`, `top_z`,
`bottom_z`).

### `sim.get_scene_state()` keys

`eef` (grip-site pose), `arm_frame` (the OSC reference frame), `base` (mobile-base pose: x axis = the direction the
robot faces), `base_joints` (forward, side, yaw, torso joint positions), `gripper_qpos` (the two finger joints),
`gripper_width_m`, `obj` (the apple's body pose), `obj_aabb_lo` / `obj_aabb_hi` (its world box), `obj_category`
(`apple`), `obj_instance` (which of the 22 apple models), `grasped` (both finger pads touch the apple), `obj_lifted_m`
(the apple's lowest point above the counter top), `sink_center` / `sink_R` / `sink_half` (the basin's interior box:
centre, axes as columns, half extents), `sink_top_z`, `counter_top_z`, `counter_center` / `counter_half`,
`distractors` (`{name: pose}`), `obj_in_sink` (the apple's centre inside the basin box: half of the success check),
`gripper_obj_far` (grip site more than 0.25 m from the apple: the other half), `success` (the task's own check).

## This task's environment

RoboCasa v0.2 `PnPCounterToSink` (robosuite 1.5.1, mujoco 3.2.6), PandaOmron with RoboCasa's default composite
controller, one fixed kitchen (layout 1, style 1), target category `apple`. Values below: the real environment at
scene seed 5000000 (not a scene of any split).

**Controller** (`HYBRID_MOBILE_BASE`, 12 numbers, 20 Hz): `[arm dpos (3), arm drot (3), gripper, base (3), torso,
mode]`. Arm: OSC_POSE delta in the arm-base frame, input [-1, 1] -> output ±[0.05, 0.05, 0.05, 0.5, 0.5, 0.5] m / rad
per step, rotation as axis-angle; values outside [-1, 1] are clipped. Gripper: +1 close, -1 open. Base: joint
velocities [facing direction, its left, yaw counter-clockwise] in [-1, 1], in the base's current frame. Torso: lift
command. Mode: +1 base mode, -1 arm mode. At the start of every scene the base faces world -y (yaw -1.571) at
x 2.75, y -1.798, in front of the sink; the arm-base frame's axes are then x = world -y, y = world +x, z = up.

**Driving.** The base at full speed (1) moves 3.7 cm or 0.066 rad per step, at 0.5 it moves 1.25 cm (0.4 cm sideways)
or 0.029 rad. The friction of its joints holds it still forward and backward up to about 0.25 and sideways up to about 0.3;
it still turns at 0.1 (0.003 rad per step). Its footprint is 0.70 m (front to back) by 0.50 m. At the
start its front is at the island cabinets; the handles of the drawers to the robot's left stick out further and stop a
base that drives along the cabinets at about x = 3.26. `--action-noise` goes to the arm numbers only. In base mode it
adds up on the arm's goal from step to step, and the next arm motion corrects it.

**Bodies** at this reset (`sim.get_object_pose` takes their names; the task's objects, world frame, quaternions w, x,
y, z):
| key (body) | pos (m, world) | quat_wxyz |
|---|---|---|
| `obj` (`obj_main`) | [3.174, -2.166, 0.95] | [0.301, -0.003, -0.011, 0.954] |
| `distr_counter` (`distr_counter_main`) | [2.236, -2.343, 0.924] | [0.022, -0.0, 0.0, 1.0] |
| `distr_sink` (`distr_sink_main`) | [2.673, -2.221, 0.793] | [-0.234, -0.0, -0.0, 0.972] |

**Robot observations** (`obs`, quaternions x, y, z, w; `robot0_base_*` = the arm-base frame):
| key | shape | value |
|---|---|---|
| `robot0_eef_pos` | [3] | [2.754, -2.049, 1.287] |
| `robot0_eef_quat` | [4] | [0.717, -0.684, 0.108, 0.08] |
| `robot0_base_pos` | [3] | [2.75, -1.798, 0.7] |
| `robot0_base_quat` | [4] | [0.0, 0.0, -0.707, 0.707] |
| `robot0_base_to_eef_pos` | [3] | [0.251, 0.004, 0.587] |
| `robot0_base_to_eef_quat` | [4] | [-0.991, -0.023, -0.133, 0.02] |
| `robot0_gripper_qpos` | [2] | [0.021, -0.021] |
| `robot0_joint_pos` | [7] | [0.003, -1.033, -0.012, -2.298, 0.037, 1.532, 0.741] |

Other observation keys: `robot0_joint_pos_cos` / `_sin` / `_vel`, `robot0_eef_quat_site`, `robot0_gripper_qvel`,
`robot0_base_to_eef_quat_site`, and for each object `obj` / `distr_counter` / `distr_sink`: `<name>_pos`,
`<name>_quat`, `<name>_to_robot0_eef_pos`, `<name>_to_robot0_eef_quat`.

**`sim.get_scene_state()`** at this reset:
- `eef`: pose, position [2.754, -2.049, 1.287] (fingers pointing down)
- `base`: pose, position [2.75, -1.798, 0.0], yaw -1.571
- `gripper_width_m`: 0.041 (open)
- `obj`: pose, position [3.174, -2.166, 0.95]; `obj_aabb_lo` [3.134, -2.207, 0.917], `obj_aabb_hi` [3.213, -2.127,
  0.981]
- `obj_category`: apple; `obj_instance`: objaverse/apple/apple_12/model.xml
- `sink_center`: [2.75, -2.249, 0.818]; `sink_half`: [0.254, 0.18, 0.102]; `sink_top_z`: 0.92
- `counter_top_z`: 0.92
- `obj_in_sink`: False; `gripper_obj_far`: True; `grasped`: False; `success`: False
