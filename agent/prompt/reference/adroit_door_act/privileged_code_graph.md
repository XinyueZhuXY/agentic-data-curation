# GaP graph privileged code (`workflow/` in a privileged code folder)

A privileged code folder holds `workflow/workflow.json` (GaP graph: nodes, subgraphs, edges, conditional edges; format
version 3) and the Python scripts its script nodes run (`workflow/scripts/`). `fx collect` / `fx code-check` run it
with `gap.execute` (graph-as-policy) on the benchmark's own environment, through this robot's GaP connector
(`benchmarks/adroit/gap_connector.py`): scene seed SEED_START + i, every control step
recorded (the action the connector sends is the demonstration's action), the episode ends at the first successful step
or after 200 steps; only successful episodes are written. **Privileged code steps are the graph's nodes**
(`step_names` = node ids `<subgraph>.<node>` in the order they first ran, `step_index` per step): `--perturb STEP:...`
matches a node id, a node name or a subgraph name, and the failure analysis splits runs by them.

Node types: `tool` (calls one connector tool with its `inputs`), `script` (runs `run(ctx, **inputs) -> dict` of a
file in `workflow/scripts/`; `ctx.tool(name, **kwargs)` calls a tool), `subgraph` (`ref` to an entry of `subgraphs`,
with its own `nodes`, `edges`, `inputs`, `outputs`, `exit`, `on_error`), `noop`, `end`. Inputs reference other nodes'
outputs with `{"$ref": "node.field"}` and a subgraph's inputs with `{"$ref": "in.name"}`; `conditional_edges` route on
a node's output field. `privileged_code/base/` is a complete example.

## GaP on this task

- The graph talks to the robot only through this robot's GaP connector (`benchmarks/adroit/gap_connector.py`): the
  robot tools and the read-only `sim.*` tools in the table below, and the tools of its skill registry.
  `robot.get_observation(cameras=...)` and `robot.get_camera_frame` give the robot's state and, per camera
  (`vil_camera`, `fixed`, or any camera `robot.list_cameras` names; 512x512 by default), RGB, metric depth, intrinsics
  and the camera pose. The graph may read the cameras and also the simulator's state through the read-only `sim.*`
  tools. Motion tools turn a target into the commands described under "This task's environment"; those commands are
  what a demonstration records. Poses are in the world frame.
- `privileged_code/base/README.md` describes the initial privileged code.
- A privileged code folder with `workflow/workflow.json` is run as a graph. Graph privileged code runs on the GPU
  machine (`fx collect`, `fx code-check`).

## This robot's connector tools

Poses are world-frame GaP `Se3Pose` dicts (`{"position": {x, y, z}, "rotation": {w, x, y, z}}`) of the palm site
`S_grasp` (inside the palm, below the knuckles). There is one hand: every `arm_id` argument is accepted and ignored.
Every robot tool that moves steps the simulator (the camera tools only read it); every `sim.*` tool only reads it.

| tool | arguments | returns / does |
|---|---|---|
| `robot.get_ee_pose` | | `{"pose"}`: the palm pose |
| `robot.get_observation` | `cameras=None, width=512, height=512` | the palm pose and its commanded target, the 6 arm / wrist joints, the 22 finger joints, the finger command, the step count; `cameras="all"` or a list of camera names adds `cameras`, one frame per camera as `robot.get_camera_frame` returns it |
| `robot.go_to_pose` | `pose, max_steps=60, pos_tol=0.01, rot_tol=0.1, speed=0.012, raise_on_fail=False, position_only=False` | moves the palm to a world pose: the commanded target moves toward it at most `speed` m (and 0.06 rad) per step; returns when the measured palm is within the tolerances: `{reached, pos_err_m, rot_err_rad, steps}`; with `raise_on_fail` a miss raises a ToolError |
| `robot.move_linear` | `direction, distance, speed=0.008, stop_when=None, max_steps=100, position_only=False` | moves the palm target along a world direction at `speed` m per step, orientation kept (push, pull, lift, lower); `stop_when` = a condition (below) that ends it early |
| `robot.rotate_palm` | `axis, angle, point=None, rate=0.05, stop_when=None, max_steps=100, position_only=False` | rotates the palm target by `angle` rad about the world line through `point` (default: the palm) along `axis`, `rate` rad per step: turn the handle about its axis, swing about the door's hinge |
| `robot.set_goal` | `pose` | sets the palm goal without waiting: it moves there during the steps of the following tools |
| `robot.set_hand` | `shape="open", closure=1.0, settle_steps=8, joints=None` | a named hand shape (below) scaled by `closure` in [0, 1] (0 = open), or 22 finger joint targets in radians (order: `robot.describe_hand`); holds the palm goal for `settle_steps` |
| `robot.open_gripper` | `settle_steps=8` | opens the hand |
| `robot.close_gripper` | `settle_steps=8, shape="power", fraction=0.0` | closes the hand into `shape`; `fraction` = remaining opening (1 open, 0 closed), the GaP gripper convention |
| `robot.wait` | `steps=10` | holds the current palm goal and finger command |
| `robot.describe_hand` | | the joint order, joint ranges, the named shapes' joint values, the motion backend |
| `robot.list_cameras` | | the scene's cameras: name, vertical field of view, pose; the largest image size |
| `robot.get_camera_frame` | `camera_name, width=512, height=512, depth=True, segmentation=False` | one camera now: `rgb` (uint8 HxWx3, row 0 = top), `depth` (float32 HxW, metres along the optical axis), `intrinsics` (3x3 K), `pose` (camera-to-world, OpenCV axes: x right, y down, z forward); `segmentation=True` adds per-pixel body ids (-1 = background) and `segmentation_bodies` (id -> MuJoCo body name). Rendered from the simulator's state without noise; it does not step the simulator |
| `robot.get_camera_pose` | `camera_name` | `{"pose"}`: the camera's world pose (OpenCV axes) |
| `sim.list_objects` | | the entities (name, kind, body, position), features, articulations and hand parts |
| `sim.get_object_pose` | `object_name` | an entity's body pose (entities below, hand parts, or any MuJoCo body name) |
| `sim.get_object_obb` | `object_name` | oriented box of its collision geometry (body frame, half extents) |
| `sim.get_feature` | `feature_name` | a named feature (below) |
| `sim.get_articulation` | `articulation_name="door"` | `door` (the hinge: angle, limits, `open_at_rad` 1.35, axis, point, progress) or `latch` (the handle's joint: angle, limits, axis, point) |
| `sim.get_scene_state` | | the task's full privileged state (below) |
| `sim.get_contacts` | | every contact between the hand and anything else: hand body, other body, world position, normal force (N) |
| `sim.evaluate_condition` | `condition` | `{"value": bool, "detail"}` for `{"flag": <scene key>}`, `{"touching": [a, b]}` (`hand`, `palm`, `thumb`, `index`, `middle`, `ring`, `little`, `handle`/`latch`, `door`, `frame`), `{"holding": {"name": "handle", "min_fingers": 2}}` (at least that many fingers (distal or middle segment) touch it), `{"near": {"a", "b", "max_m"}}` (`palm`, `handle`, `handle_tip` or an entity), `{"articulation": {"name": "door" or "latch", "above" / "below": rad}}`, `{"success": true}`, combined with `{"all": [...]}`, `{"any": [...]}`, `{"not": c}` |
| `sim.get_success` | | the task's own success check now, and the step count |

**Motion backend:** a palm target becomes arm + wrist joint targets by damped-least-squares IK over the 4 arm joints
(forearm slide `ARTz`, rotations `ARRx`, `ARRy`, `ARRz`) and the 2 wrist joints (`WRJ1`, `WRJ0`) every step, within
the joint limits; the arm / wrist joint targets are sent closed loop on the measured joints (`q_des + 2 (q_des - q)`)
with gravity compensation. `position_only=True` (on the three palm-moving tools) solves the IK for the palm's position
alone and leaves its orientation free, which reaches further (the 4 + 2 joints have limits) at the cost of the palm's
orientation. Fingers take their joint targets directly.

**Hand shapes** (22 finger joint targets; `robot.describe_hand` lists the values): `open` (all
straight), `power` (all four fingers and the thumb curled round: a fist round a bar), `wrap` (fingers curled less,
thumb opposed: round a thicker object), `hook` (fingers bent at the middle and tip joints, knuckles straight, thumb
out: pulling on a bar without enclosing it), `pinch` (index and thumb tips together, the other fingers out of the way).

**Entities:** `door` (the door leaf, articulation `door_hinge`), `latch` / `handle` (the latch body that carries the
lever handle, articulation `latch`), `frame` (the door frame: its position is the scene's randomization), `table`,
`hand` (the forearm root). Hand parts: `palm`, `thumb`, `index`, `middle`, `ring`, `little` (distal segments).
**Features:** `handle` (`pose` at the lever's centre in the latch frame, `center`, `axis` (lever direction),
`half_length_m` 0.1, `radius_m` 0.02, `tip` (the lever's free end, site `S_handle`), `turn_axis`, `turn_center` (the
latch joint's axis and hub)), `hinge` (`point`, `axis`: the door's hinge line), `door_face` (`normal`: out of the door
towards the hand, `pose`).

### `sim.get_scene_state()` keys for Adroit Door

`palm` (palm pose), `fingertips` (tip positions of `index`, `middle`, `ring`, `little`, `thumb`), `hand_qpos` (28
joint positions, the action order), `door_frame` / `door_frame_pos` (the frame body), `door` (the door leaf pose),
`door_hinge` (rad; 0 shut, opens positively towards the hand), `door_hinge_range` [0, 1.57], `door_open_angle` 1.35
(the success threshold), `hinge_axis`, `hinge_point` (world), `latch` (latch body pose), `latch_angle` (rad; positive
= the lever turned down), `latch_range` [0, 1.8], `latch_axis`, `lever_center`, `lever_axis`, `lever_half_length` 0.1,
`lever_radius` 0.02, `handle` (lever tip, site `S_handle`), `palm_to_handle` (handle tip minus palm), `door_normal`,
`hand_on_handle` / `hand_on_door` / `hand_on_frame` (contacts), `door_open` (the hinge at or past 1.35), `success`
(the task's own check).

## This task's environment

`AdroitHandDoor-v1` (Gymnasium-Robotics 1.4.2, gymnasium 1.4.0, mujoco 3.17.0), wrapped by `benchmarks/adroit/env.py`.
Values below: the real environment at scene seed 4000000.

**Action**: 28 numbers in [-1, 1], absolute position targets for the actuated joints in this order: `A_ARTz`,
`A_ARRx`, `A_ARRy`, `A_ARRz`, `A_WRJ1`, `A_WRJ0`, then index `FFJ3..0`, middle `MFJ3..0`, ring `RFJ3..0`, little
`LFJ4..0`, thumb `THJ4..0`; the environment maps each to its actuator's control range (`ctrl = mean + a * half
range`) and clips. Arm actuators have gain 500 and position bias -200 (they hold the joint where 500 ctrl = 200 q
against gravity), wrist 10 / -10, fingers 1 / -1. Physics step 0.002 s, 5 per control step: 100 control steps per
second. Gravity on.

**Scene**: the door frame body at x ~ U[-0.30, -0.20], y ~ U[0.25, 0.35], z ~ U[0.252, 0.35] (the environment's own
`reset_model`, seeded by the scene seed); every robot joint starts at 0 and every velocity at 0. The door leaf is
0.29 m to +x of the frame body; its hinge line is vertical at the frame's +x post (`hinge_point`), damping 1,
friction loss 2; the latch joint (friction loss 5) is a horizontal axis through the latch hub, 0.15 m to -x of the door
centre; the lever handle sticks out 0.15 m in front of the door. The door only swings once the latch is turned to
about 1.4 rad or more.

**Bodies** at this reset (`sim.get_object_pose` takes their names; world frame, quaternions w, x, y, z):
| key (body) | pos (m, world) | quat_wxyz |
|---|---|---|
| `table` | [0.0, 0.0, 0.0] | [1.0, 0.0, 0.0, 0.0] |
| `frame` | [-0.26, 0.282, 0.329] | [1.0, 0.0, 0.0, 0.0] |
| `door` | [0.03, 0.282, 0.329] | [1.0, 0.0, 0.0, 0.0] |
| `latch` | [-0.12, 0.282, 0.304] | [1.0, 0.0, 0.0, 0.0] |

**Robot observations** (`obs`): `hand_qpos` [28] (all 0 at reset), `palm_pos` [3] ([-0.007, -0.2, 0.15]),
`palm_xmat` [9] (the palm's rotation matrix, row-major); with cameras also `vil_camera_image`, `fixed_image`
(224x224x3).

**`sim.get_scene_state()`** at this reset: `palm` at [-0.007, -0.2, 0.15]; `door_hinge` 0.0; `latch_angle` 0.0;
`hinge_point` [0.34, 0.282, 0.329], `hinge_axis` [0, 0, 1]; `latch` at [-0.12, 0.282, 0.304], `latch_axis` [0, 1, 0];
`lever_center` [-0.02, 0.132, 0.304], `lever_axis` [1, 0, 0]; `handle` (tip) [0.03, 0.132, 0.304]; `door_normal`
[0, -1, 0]; `palm_to_handle` [0.036, 0.332, 0.153]; all contact flags False; `success` False.
