<!-- dexmimicgen_pouring_act: this setting's facts, one `## KEY` section per placeholder of prompt/template.md (shared wording lives there); `python3 agent/prompt/fill.py dexmimicgen_pouring_act` writes the prompt -->

## A_POLICY

an ACT policy

## POLICY

ACT

## TASK_NAME

DexMimicGen Pouring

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

- **Robot and scene:** a Fourier GR-1 humanoid (fixed lower body: arms, waist and head) with two six-actuator Fourier
  dexterous hands (robosuite 1.5.1 / DexMimicGen `TwoArmPouring`), at a table with a cup holding a ball (left), a bowl
  (middle) and a green pad (right).
- **Task goal:** pour the ball from the cup into the bowl, then put the bowl on the pad.
- **Randomization:** the cup's position (x in [-0.15, -0.05] m, y in [0.10, 0.15] m from the table centre) and the
  bowl's (x in [-0.15, -0.05], y in [-0.15, -0.10]); the ball is dropped into the cup at reset; small noise on the
  robot's initial joints. The pad is fixed.
- **Success check:** the simulator's own check, on the same step: the ball touches the bowl and is within 10 cm of its
  centre (horizontally); the bowl touches the pad, stands upright (its axis within about 18 degrees of vertical) and
  is within 6 cm of the pad's centre.
- **Episode length:** at most 400 control steps (20 s at 20 Hz).

## POLICY_IO

- **Policy:** LeRobot ACT.
- **Observations:** three cameras, `agentview` (in front of the robot, looking at the table) and the wrist cameras
  `robot0_eye_in_right_hand` and `robot0_eye_in_left_hand`, 224x224 RGB; each hand's pose and joints
  (`robot0_right_eef_pos` (3), `robot0_right_eef_quat` (4), `robot0_right_gripper_qpos` (11), the same for `left`).
- **Actions:** 24 numbers per control step: the right hand's target pose (position (3) and rotation as an axis-angle
  (3), absolute, in the world frame), the left hand's target pose (6), the right hand's six joint targets and the left
  hand's (radians: pinky, ring, middle, index, thumb bend, thumb rotation; 0 = open, about 1.5 = curled; thumb rotation
  1.57 opposes the thumb), exactly the action a demonstration records. A whole-body inverse-kinematics controller (mink)
  moves the arms and waist to reach both targets; 20 control steps per second.

## START_CODE

Privileged code written as a GaP graph (graph-as-policy): `workflow/workflow.json` (nodes, subgraphs and the edges between them) and the Python scripts its nodes run (`workflow/scripts/`). A coding agent wrote it; its report (`reference/privileged_code_README.md`) gives its results when it was written; on this environment it succeeded on 500 of the 500 held-out scenes. Its steps are its graph nodes. `fx collect` and `fx code-check` run it on the benchmark's environment (how: `reference/privileged_code_graph.md`).

## START_DATA

1,000 demonstrations collected from `privileged_code/base` (successful episodes only).

## START_POLICY

1 policy trained with the official recipe on `initial` (training seed 101), checkpoints every 10% of training. Its last checkpoint succeeds on **84.0%** of the 200 held-out evaluation scenes.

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

LeRobot ACT (`policies/recipes/act_lerobot.yaml`): chunks of 40 actions, batch 128, lr 1e-4 with 1,000 warm-up steps and a cosine schedule, an ImageNet ResNet-18 backbone, 100,000 steps, checkpoints every 10% of the run; three 224x224 cameras and the 36 proprioceptive numbers above.

## STEP_MEANING

a checkpoint's training step

## INFERENCE

default 20 (1 s), at most 40.

## CODE_FORMS

 as another graph (a graph may read the cameras and also the simulator's state)

## DATA_EXTRA

- **Images.** Your collects get their camera images rendered from the recorded states the same way as `initial`.

## COST_COLLECT

about 1-1.5 hours per 1,000 demonstrations, including rendering the images (longer when the privileged code fails often: every attempt is simulated; only successful demonstrations are kept and charged)

## COST_TRAIN

about 5-8 hours on one GPU

## COST_EVAL

about 4-7 minutes (the policy runs on CPU; the cameras render every step)
