# GaP graph privileged code (`workflow/` in a privileged code folder)

A privileged code folder holds `workflow/workflow.json` (GaP graph: nodes, subgraphs, edges, conditional edges; format
version 3) and the Python scripts its script nodes run (`workflow/scripts/`). `fx collect` / `fx code-check` run it
with `gap.execute` (graph-as-policy) on the benchmark's own environment, through this robot's GaP connector
(`benchmarks/robocasa/gap_connector.py`): scene seed SEED_START + i, every
control step recorded (the action the connector sends is the demonstration's action), the episode ends at the first
successful step or after 720 steps; only successful episodes are written. **Privileged code steps are the graph's
nodes** (`step_names` = node ids `<subgraph>.<node>` in the order they first ran, `step_index` per step):
`--perturb STEP:...` matches a node id, a node name or a subgraph name, and the failure analysis splits runs by them.

Node types: `tool` (calls one connector tool with its `inputs`), `script` (runs `run(ctx, **inputs) -> dict` of a
file in `workflow/scripts/`; `ctx.tool(name, **kwargs)` calls a tool), `subgraph` (`ref` to an entry of `subgraphs`,
with its own `nodes`, `edges`, `inputs`, `outputs`, `exit`, `on_error`), `noop`, `end`. Inputs reference other nodes'
outputs with `{"$ref": "node.field"}` and a subgraph's inputs with `{"$ref": "in.name"}`; `conditional_edges` route on
a node's output field. `privileged_code/base/` is a complete example.

## GaP on this task

- The graph talks to the robot only through this robot's GaP connector (`benchmarks/robocasa/gap_connector.py`): the
  robot tools and the read-only `sim.*` tools in the table below, and the tools of its skill registry.
  `robot.get_observation(cameras=...)` and `robot.get_camera_frame` give the robot's state and, per camera (`egoview`,
  or any camera `robot.list_cameras` names; 512x512 by default), RGB, metric depth, intrinsics and the camera pose.
  The graph may read the cameras and also the simulator's state through the read-only `sim.*` tools. Motion tools turn
  a target into the commands described under "This task's environment"; those commands are what a demonstration
  records. Poses are in the world frame.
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
| `robot.get_home_pose` | `arm_id` | the hand's grip-site pose at the episode start (a safe pose to retreat to) |
| `robot.get_observation` | `cameras=None, width=512, height=512` | both hands' poses and current hand commands, the step count; `cameras="all"` or a list of camera names adds `cameras`, one frame per camera as `robot.get_camera_frame` returns it |
| `robot.go_to_pose` | `pose, arm_id=0, max_steps=150, pos_tol=0.01, rot_tol=0.1, raise_on_fail=False` | moves one hand (the other holds its goal); `{reached, pos_err_m, rot_err_rad, steps}` |
| `robot.go_to_poses` | `poses={"0": pose, "1": pose}, max_steps, pos_tol, rot_tol` | both hands at once |
| `robot.move_linear` | `direction, distance, arm_id=0, speed=0.006, stop_when=None, max_steps=200` | moves a hand along a world direction at `speed` m per step; `stop_when` = a condition (below) |
| `robot.set_goal` | `pose, arm_id` | sets a hand's goal without waiting (it moves during the following tools' steps) |
| `robot.set_hand` | `shape="open", closure=1.0, arm_id=0, settle_steps=15, joints=None` | a named hand shape (below) at `closure` in [0, 1] (1 = the shape, 0 = open), or six joint targets `joints` |
| `robot.open_gripper` | `arm_id=0, settle_steps=15` | opens the hand |
| `robot.close_gripper` | `arm_id=0, settle_steps=15, shape="closed", fraction=0.0` | closes the hand into `shape` (any named shape but `open`); `fraction` = remaining opening (1 open, 0 closed) |
| `robot.wait` | `steps=10` | holds the current goals and hand commands |
| `robot.describe_hand` | `arm_id` | joint order, the named shapes' values, units and limits, the current command and finger joints, the motion backend |
| `robot.list_cameras` | | the scene's cameras: name, vertical field of view, pose; the largest image size |
| `robot.get_camera_frame` | `camera_name, width=512, height=512, depth=True, segmentation=False` | one camera now: `rgb` (uint8 HxWx3, row 0 = top), `depth` (float32 HxW, metres along the optical axis), `intrinsics` (3x3 K), `pose` (camera-to-world, OpenCV axes: x right, y down, z forward); `segmentation=True` adds per-pixel body ids (-1 = background) and `segmentation_bodies` (id -> MuJoCo body name). Rendered from the simulator's state without noise; it does not step the simulator |
| `robot.get_camera_pose` | `camera_name` | `{"pose"}`: the camera's world pose (OpenCV axes) |
| `sim.list_objects` | | the task's entities (name, kind, body, movable, position; the object's category / instance), features, the language instruction |
| `sim.get_object_pose` | `object_name` | an entity's body pose (entities below, or any MuJoCo body name) |
| `sim.get_object_obb` | `object_name` | oriented box of its collision geometry (body frame, half extents) |
| `sim.get_feature` | `feature_name` | a named feature (below) |
| `sim.get_articulation` | `articulation_name="microwave_door"` | the door hinge: angle (rad, 0 closed), door state (0 closed .. 1 open), hinge position / axis, handle, closing direction |
| `sim.get_microwave` | | door state, hinge, handle, closing direction, interior box corners and centre, `obj_inside`, `door_closed` |
| `sim.get_scene_state` | | the task's full privileged state (below) |
| `sim.evaluate_condition` | `condition` | `{"value", "detail"}` for `{"flag": <scene key>, "arm_id": a}` (per-arm flags such as `holding`, `hand_obj`), `{"touching": [arm_id or entity, entity]}`, `{"near": {"a", "b", "max_m"}}`, `{"articulation": {"below"/"above": door state}}`, `{"upright": {"name", "max_deg"}}`, `{"lifted": {"above_z": m}}`, `{"success": true}`, combined with `{"all": [...]}`, `{"any": [...]}`, `{"not": c}` |
| `sim.get_success` | | the task's own success check now, and the step count |

**Hands.** A hand command is six joint-position targets in radians, `[pinky, ring, middle, index, thumb_bend,
thumb_rotation]` (each finger drives its two joints, the thumb bend its two pitch joints); the hand clips them to the
joints' ranges, so values <= 0 are fully open and the fingers bend at most 1.57, the thumb 1.22, its rotation 1.74
(1.74 = opposed to the fingers). Named shapes (`robot.describe_hand` lists their values): `open` and `closed` (=
`power`) are the two commands of the released demonstrations (`[-1.5]*4 + [-3, 3]`, `[1.5]*4 + [3, 3]`); `wrap`
(fingers wrapped, thumb half bent), `pinch` (index and thumb only), `hook` (four fingers bent, thumb straight: hook a
handle or a door edge) and `point` (index straight, the rest closed: push with a fingertip). A shape at `closure` c <
1 interpolates the effective joint targets from open to the shape. Contact and holding: `sim.evaluate_condition` with
`{"flag": "holding", "arm_id": a}`, `{"flag": "hand_obj", "arm_id": a}`, `{"touching": [arm_id, "microwave_door"]}`.

Motion backend: absolute grip-site targets for the GR-1's whole-body mink IK over arms and waist. Tools take and return
world-frame poses; the connector converts the commanded target to the robot's base frame (`robot0_base`, the
controller's input frame) and moves it toward the goal by at most 1.2 cm / 0.08 rad per step.

**Scene state** (`sim.get_scene_state()`, world frame): `obj` (object body pose), `obj_center` (its bounding-box
centre), `obj_bottom_z` / `obj_top_z`, `obj_half` (half extents, object frame), `obj_cat` / `obj_inst`, `obj_radius`,
`eef` / `eef_base` ([right, left] grip-site poses in world / base frame), `hand_q` (11 joint values per hand: thumb
rotation, thumb bend (2), then index, middle, ring, pinky (2 each)), `hand_closed` (mean finger joint > 0.6 rad),
`hand_obj` (hand-object contact per hand), `obj_on_table`, `holding` (per hand: touches the object and the object is
off the table), `success`.

Potato to Microwave adds `mw` (= `sim.get_microwave()`: `door`, `q`, `hinge_pos`, `hinge_axis`, `handle`,
`close_dir`, `door_pose`, `int` (interior box corners p0, px, py, pz), `int_center`, `obj_inside`, `door_closed`) and
`hand_door` (hand-door contact per hand).

**Entities:** `obj` (the potato), `microwave` (fixed), `microwave_door` (articulation; its body), back-edge
distractors. **Features:** `obj_center`, `microwave_interior` (centre pose, corners), `microwave_handle` (position,
closing direction), `microwave_hinge` (position, axis).

## This task's environment

`PnPPotatoToMicrowaveClose` (robocasa-gr1-tabletop-tasks 4840e67, robosuite 1.5.1, mujoco 3.2.6), built from the
released dataset's `env_args` (`benchmarks/robocasa/tasks/potato_microwave.env.json`). Robot and controller as in all
GR-1 tabletop tasks: `GR1ArmsAndWaistFourierHands`, `WHOLE_BODY_MINK_IK` (absolute grip-site targets in the base
frame), action `[right pos(3), right axis-angle(3), left pos(3), left axis-angle(3), right hand(6), left hand(6)]`,
20 Hz. The door hinge is on the microwave's left; the door starts 90-100% open (hinge angle about -1.4 to -1.57 rad) and
closes by rotating about the hinge axis toward angle 0; the task needs it fully closed. The released demonstrations
grasp the potato with the right hand and close the door with the left hand in about 9 of 10 episodes.
