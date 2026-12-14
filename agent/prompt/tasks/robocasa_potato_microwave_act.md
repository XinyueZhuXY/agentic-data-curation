<!-- robocasa_potato_microwave_act: this setting's facts, one `## KEY` section per placeholder of prompt/template.md (shared wording lives there); `python3 agent/prompt/fill.py robocasa_potato_microwave_act` writes the prompt -->

## A_POLICY

an ACT policy

## POLICY

ACT

## TASK_NAME

RoboCasa GR-1 Potato to Microwave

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

- **Robot and scene:** a Fourier GR-1 humanoid (fixed lower body: two 7-joint arms, a 3-joint waist and the head) with
  two six-actuator Fourier dexterous hands (RoboCasa GR-1 tabletop tasks, NVIDIA's GR00T N1 benchmark;
  `PnPPotatoToMicrowaveClose`), at a kitchen counter with a potato and a microwave whose door stands open.
- **Task goal:** pick up the potato, place it into the microwave and close the microwave.
- **Randomization:** the potato (mesh instances) and its position, the door's initial opening (90-100%), the counter's
  and the room's textures, vegetables at the back edge.
- **Success check:** the simulator's own check, on the same step: the potato's centre is inside the microwave's
  interior and the door is closed (door state at most 0.005 of fully open).
- **Evaluation scenes:** a start scene in which the potato leaves the counter while the robot holds still is left out for
  every policy. Submissions and code checks run the next valid scene in its place, development evaluations run
  without it.
- **Episode length:** at most 720 control steps (36 s at 20 Hz).

## POLICY_IO

- **Policy:** LeRobot ACT.
- **Observations:** one camera, the head camera `egoview` (looking down at the table from the robot's head), 224x224
  RGB with the crop of the released GR00T data (the 1280x800 view cropped to its central lower part, resized and
  letterboxed); each hand's pose and joints (`robot0_right_eef_pos` (3), `robot0_right_eef_quat` (4),
  `robot0_right_gripper_qpos` (11), the same for `left`).
- **Actions:** 24 numbers per control step: the right hand's target pose (position (3) and rotation as an axis-angle
  (3), absolute, in the robot's base frame `robot0_base`), the left hand's target pose (6), the right hand's six joint
  targets and the left hand's ([pinky, ring, middle, index, thumb bend, thumb rotation]; RoboCasa's range: open = -1.5,
  -1.5, -1.5, -1.5, -3, 3 and closed = 1.5, 1.5, 1.5, 1.5, 3, 3, the only two commands the released demonstrations
  use), exactly the action a demonstration records. A whole-body inverse-kinematics controller (mink) moves the arms and
  the waist to reach both targets; 20 control steps per second.

## START_CODE

Privileged code written as a GaP graph (graph-as-policy): `workflow/workflow.json` (nodes, subgraphs and the edges between them) and the Python scripts its nodes run (`workflow/scripts/`). A coding agent wrote it; its report (`reference/privileged_code_README.md`) gives its results when it was written; on this environment it succeeded on 354 of the 500 valid held-out scenes. Its steps are its graph nodes. `fx collect` and `fx code-check` run it on the benchmark's environment (how: `reference/privileged_code_graph.md`).

## START_DATA

1,000 demonstrations collected from `privileged_code/base` (successful episodes only).

## START_POLICY

1 policy trained with the official recipe on `initial` (training seed 101), checkpoints every 10% of training. Its last checkpoint succeeds on **68.0%** of the 200 held-out evaluation scenes.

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

in units of 5 cm on the hand target positions and 0.5 rad on the target rotations; the hand joints get no noise

## RECIPE

LeRobot ACT (`policies/recipes/act_lerobot.yaml`): chunks of 40 actions, batch 128, lr 1e-4 with 1,000 warm-up steps and a cosine schedule, an ImageNet ResNet-18 backbone, 100,000 steps, checkpoints every 10% of the run; the 224x224 head camera and the 36 proprioceptive numbers above.

## STEP_MEANING

a checkpoint's training step

## INFERENCE

default 20 (1 s), at most 40.

## CODE_FORMS

 as another graph (a graph may read the cameras and also the simulator's state)

## DATA_EXTRA

- **Images.** Your collects get their camera images rendered from the recorded states the same way as `initial`.

## COST_COLLECT

about 2-4 hours per 1,000 demonstrations, including rendering the images (longer when the privileged code fails often: every attempt is simulated; only successful demonstrations are kept and charged)

## COST_TRAIN

about 2-4 hours on one GPU

## COST_EVAL

about 12-24 minutes (the policy runs on CPU; the head camera renders every step)
