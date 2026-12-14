<!-- robocasa_pnp_counter_to_sink_act: this setting's facts, one `## KEY` section per placeholder of prompt/template.md (shared wording lives there); `python3 agent/prompt/fill.py robocasa_pnp_counter_to_sink_act` writes the prompt -->

## A_POLICY

an ACT policy

## POLICY

ACT

## TASK_NAME

RoboCasa Pick Counter to Sink

## HELDOUT_N

200

## TARGET

199

## BENCH_DEMOS

1,000

## DATA_LIMIT

Every training, and so every submitted policy, uses at most 1,000 demonstrations; you may collect more and choose which to train on.

## MAX_LENGTH

5x

## TASK

- **Robot and scene:** RoboCasa's PandaOmron mobile manipulator (a Panda arm with a parallel gripper on an Omron
  mobile base with a torso lift) in a RoboCasa kitchen (RoboCasa v0.2 `PnPCounterToSink`, robosuite 1.5.1), one fixed
  kitchen: floor plan (layout) 1 and style 1 in every scene. The robot starts facing the sink, which is set in a
  counter; the apple lies on the counter to the left or right of the sink.
- **Task goal:** pick the apple from the counter and place it in the sink.
- **Randomization:** the apple model (one of RoboCasa's 22 Objaverse apples, with its own size and shape), its position
  on the counter to the left or right of the sink (about 0.3 to 0.58 m to the robot's side and 0.2 to 0.53 m in front
  of the base) and its rotation about the vertical (any); two distractor objects of any RoboCasa category, one on the
  counter beside the sink and one, always washable, in the sink (a different category and model in every scene); small
  noise on the arm's initial joints. The kitchen (layout, style, textures, fixtures), the lighting and the robot base's starting
  pose are the same in every scene.
- **Requirement:** the robot drives its mobile base to the apple and drives it back to the sink with the apple held,
  instead of reaching from one place. An episode counts as driven when the base gets at least 0.25 m away from its
  start and covers at least 0.50 m in all. Every code check, collect, evaluation and submission reports, beside the
  simulator's own success check, in how many episodes the robot succeeded and drove.
- **Success check:** the simulator's own check, on the same step: the apple's centre is inside the sink basin's
  interior box and the gripper is more than 25 cm from the apple.
- **Evaluation scenes:** a start scene in which the apple leaves the counter while the robot holds still is left out for
  every policy. Submissions and code checks run the next valid scene in its place, development evaluations run
  without it.
- **Episode length:** at most 700 control steps (35 s at 20 Hz).

## POLICY_IO

- **Policy:** LeRobot ACT.
- **Observations:** RoboCasa's three policy cameras, `robot0_agentview_left` and `robot0_agentview_right` (mounted on
  the mobile base, looking forward over the counter from the left and the right) and the wrist camera
  `robot0_eye_in_hand`, 128x128 RGB (the resolution of RoboCasa's own datasets); RoboCasa's proprioceptive inputs: the
  gripper pose in the arm-base frame (`robot0_base_to_eef_pos` (3), `robot0_base_to_eef_quat` (4)), the arm-base pose
  in the world (`robot0_base_pos` (3), `robot0_base_quat` (4)) and the finger joints (`robot0_gripper_qpos` (2)).
- **Actions:** 12 numbers per control step: the arm's operational-space delta command (3 translation, 3 rotation, in
  the arm-base frame, each in [-1, 1], where 1 is 5 cm or 0.5 rad per step), the gripper (+1 close, -1 open), the
  mobile base's velocities (forward, sideways, turn, each in [-1, 1]), the torso lift and the base/arm mode (+1 / -1),
  exactly the action a demonstration records; 20 control steps per second.

## START_CODE

Privileged code written as a GaP graph (graph-as-policy): `workflow/workflow.json` (nodes, subgraphs and the edges between them) and the Python scripts its nodes run (`workflow/scripts/`). A coding agent wrote it; its report (`reference/privileged_code_README.md`) gives its results when it was written; on this environment it succeeded on 500 of the 500 valid held-out scenes. Its steps are its graph nodes. `fx collect` and `fx code-check` run it on the benchmark's environment (how: `reference/privileged_code_graph.md`).

## START_DATA

1,000 demonstrations collected from `privileged_code/base` (successful episodes only).

## START_POLICY

1 policy trained with the official recipe on `initial` (training seed 101), checkpoints every 10% of training. Its last checkpoint succeeds on **96.5%** of the 200 held-out evaluation scenes.

## REFERENCE

`privileged_code_README.md` (the initial privileged code's report), `privileged_code_graph.md` (how GaP graph privileged code is run, this robot's connector tools and this task's simulator facts), `data_format.md` (the layout of demos and evaluation records) and `videos.md` (contact sheets and key frames, and the cameras and objects of `fx visibility`).

## BUDGET_DEMOS

10,000

## TRAIN_UNIT

steps

## BUDGET_TRAIN

4,000,000

## FULL_TRAININGS

40

## FULL_LENGTH

100,000

## BUDGET_SUBMISSIONS

3

## NOISE_UNITS

in action units of the arm numbers, where 1 is 5 cm or 0.5 rad per step; only the arm's six numbers get noise, never the gripper, base, torso or mode numbers

## RECIPE

LeRobot ACT (`policies/recipes/act_lerobot.yaml`): chunks of 40 actions, batch 128, lr 1e-4 with 1,000 warm-up steps and a cosine schedule, an ImageNet ResNet-18 backbone, 100,000 steps, checkpoints every 10% of the run; three 128x128 cameras and the 16 proprioceptive numbers above.

## STEP_MEANING

a checkpoint's training step

## INFERENCE

default 20 (1 s), at most 40.

## CODE_FORMS

 as another graph (a graph may read the cameras and also the simulator's state)

## DATA_EXTRA

- **Images.** Your collects get their camera images rendered from the recorded states the same way as `initial`.

## COST_COLLECT

about 1.5-2 hours per 1,000 demonstrations, including rendering the images (longer when the privileged code fails often: every attempt is simulated; only successful demonstrations are kept and charged)

## COST_TRAIN

about 4 hours on one GPU

## COST_EVAL

about 7-9 minutes (the policy runs on CPU; the cameras render every step; a failed episode runs all 700 steps)
