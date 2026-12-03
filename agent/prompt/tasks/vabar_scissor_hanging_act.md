<!-- vabar_scissor_hanging_act: this setting's facts, one `## KEY` section per placeholder of prompt/template.md (shared wording lives there); `python3 agent/prompt/fill.py vabar_scissor_hanging_act` writes the prompt -->

## A_POLICY

an ACT policy

## POLICY

ACT

## TASK_NAME

VABAR Scissor Hanging

## HELDOUT_N

200

## TARGET

199

## BENCH_DEMOS

200

## DATA_LIMIT

Every training, and so every submitted policy, uses at most 1,000 demonstrations; you may collect more and choose which to train on.

## MAX_LENGTH

5x

## TASK

- **Robot and scene:** two YAM arms (VABAR benchmark on RoboSimStudio with Newton physics,
  `tool_hanging/scissors_level1`).
- **Task goal:** pick up the pair of scissors from the table and hang it on the pegboard hook by one of its handle bows.
- **Randomization:** the scissors' pose varies between episodes.
- **Success check:** VABAR's own goal (a handle bow encloses the hook's shank, the scissors bear on the hook with at
  least 0.2 N and are at rest) holding for 120 consecutive control steps (2 s) while no part of the robot touches the
  scissors, so they hang on their own; the episode ends then.
- **Episode length:** at most 3,000 control steps (50 s at 60 Hz).

## POLICY_IO

- **Policy:** LeRobot ACT.
- **Observations:** the two wrist cameras (`eye_in_hand_left`, `eye_in_hand_right`, 180x320 RGB) and both arms'
  joints and grippers (14).
- **Actions:** the 14 joint targets for 6 control steps later, once every 6 control steps (10 decisions per second;
  the robot moves to each target smoothly in between).

## START_CODE

Privileged code written as a GaP graph (graph-as-policy): `workflow/workflow.json` (nodes, subgraphs and the edges between them) and the Python scripts its nodes run (`workflow/scripts/`). A coding agent wrote it from camera images (RGB, depth, camera calibration) and the robot's own state, never the simulator's object state; it succeeded on 200 of 200 held-out scenes (its report: `reference/privileged_code_README.md`). Its steps are its graph nodes. `fx collect` and `fx code-check` run it on the benchmark's environment (how: `reference/privileged_code_graph.md`).

## START_DATA

200 demonstrations collected from `privileged_code/base` (successful episodes only).

## START_POLICY

1 policy trained with the official recipe on `initial` (training seed 101), checkpoints every 10% of training. Its last checkpoint succeeds on **8.5%** of the 200 held-out evaluation scenes.

## REFERENCE

`privileged_code_README.md` (the initial privileged code's report), `privileged_code_graph.md` (how GaP graph privileged code is run), `data_format.md` (the layout of demos and evaluation records) and `videos.md` (contact sheets and key frames, and the cameras and objects of `fx visibility`).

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

radians of joint angle, on the arm joints; grippers are not noised

## RECIPE

LeRobot ACT (`policies/recipes/act_lerobot.yaml`): chunks of 40 actions, batch 128, lr 1e-4 with 1,000 warm-up steps and a cosine schedule, an ImageNet ResNet-18 backbone, 21M parameters, 100,000 steps, checkpoints every 10% of the run.

## STEP_MEANING

a checkpoint's training step

## INFERENCE

default 20 (2 s), at most 40.

## CODE_FORMS

 as another graph

## DATA_EXTRA

- **Images.** Your collects get the policy's camera images rendered from the recorded states the same way as
  `initial`.

## COST_COLLECT

about 2 episodes per minute, plus about 1 minute per demonstration to render the policy's cameras (only successful demonstrations are kept and charged)

## COST_TRAIN

about 5 hours on one GPU with 200 demos

## COST_EVAL

tens of minutes
