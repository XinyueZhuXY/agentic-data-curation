<!-- dexmimicgen_drawer_cleanup_act: this setting's facts, one `## KEY` section per placeholder of prompt/template.md (shared wording lives there); `python3 agent/prompt/fill.py dexmimicgen_drawer_cleanup_act` writes the prompt -->

## A_POLICY

an ACT policy

## POLICY

ACT

## TASK_NAME

DexMimicGen Drawer Cleanup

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

- **Robot and scene:** two Panda arms side by side, each with a six-actuator Inspire dexterous hand instead of a
  gripper (robosuite 1.5.1 / DexMimicGen `TwoArmDrawerCleanup`). `robot0` is the right arm and hand, `robot1` the
  left. A red cabinet with one sliding drawer stands on the table on the right; a mug stands on the left.
- **Task goal:** put the mug into the drawer and close the drawer.
- **Randomization:** the mug's position (x in [-0.30, -0.15] m, y in [0.20, 0.40] m from the table centre) and its
  rotation about the vertical (any angle), plus small noise on both arms' initial joints. The cabinet and drawer are
  fixed.
- **Success check:** the simulator's own check, on the same step: the drawer is closed (its slide joint above -0.01 m;
  it opens towards negative values) and the mug touches the drawer's floor.
- **Episode length:** at most 550 control steps (27.5 s at 20 Hz).

## POLICY_IO

- **Policy:** LeRobot ACT.
- **Observations:** three cameras, `agentview` (above and behind the robots) and the two wrist cameras
  `robot0_eye_in_hand` and `robot1_eye_in_hand`, 224x224 RGB; each hand's pose and joints (`robot0_eef_pos` (3),
  `robot0_eef_quat` (4), `robot0_gripper_qpos` (12), the same for `robot1`).
- **Actions:** 24 numbers per control step: for robot0 then robot1, the arm's operational-space delta command (3
  translation, 3 rotation, in the robot's base frame, each in [-1, 1], where 1 is 5 cm or 0.5 rad per step) followed by
  the hand's six joint targets in radians (pinky, ring, middle, index, thumb bend, thumb rotation; 0 = open, about 1.5 =
  curled; thumb rotation 1.57 opposes the thumb), exactly the action a demonstration records; 20 control steps per
  second.

## START_CODE

Privileged code written as a GaP graph (graph-as-policy): `workflow/workflow.json` (nodes, subgraphs and the edges between them) and the Python scripts its nodes run (`workflow/scripts/`). A coding agent wrote it; its report (`reference/privileged_code_README.md`) gives its results when it was written; on this environment it succeeded on 495 of the 500 held-out scenes. Its steps are its graph nodes. `fx collect` and `fx code-check` run it on the benchmark's environment (how: `reference/privileged_code_graph.md`).

## START_DATA

1,000 demonstrations collected from `privileged_code/base` (successful episodes only).

## START_POLICY

1 policy trained with the official recipe on `initial` (training seed 101), checkpoints every 10% of training. Its last checkpoint succeeds on **50.5%** of the 200 held-out evaluation scenes.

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

in action units of the arm numbers, where 1 is 5 cm or 0.5 rad per step; only each arm's six numbers get noise, never the hand joints

## RECIPE

LeRobot ACT (`policies/recipes/act_lerobot.yaml`): chunks of 40 actions, batch 128, lr 1e-4 with 1,000 warm-up steps and a cosine schedule, an ImageNet ResNet-18 backbone, 100,000 steps, checkpoints every 10% of the run; three 224x224 cameras and the 38 proprioceptive numbers above.

## STEP_MEANING

a checkpoint's training step

## INFERENCE

default 20 (1 s), at most 40.

## CODE_FORMS

 as another graph (a graph may read the cameras and also the simulator's state)

## DATA_EXTRA

- **Images.** Your collects get their camera images rendered from the recorded states the same way as `initial`.

## COST_COLLECT

about 1-2 hours per 1,000 demonstrations, including rendering the images (longer when the privileged code fails often: every attempt is simulated; only successful demonstrations are kept and charged)

## COST_TRAIN

about 5-7 hours on one GPU

## COST_EVAL

about 4-11 minutes (the policy runs on CPU; the cameras render every step)
