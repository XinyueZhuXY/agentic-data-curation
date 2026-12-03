<!-- robotwin_pick_dual_bottles_dp: this setting's facts, one `## KEY` section per placeholder of prompt/template.md (shared wording lives there); `python3 agent/prompt/fill.py robotwin_pick_dual_bottles_dp` writes the prompt -->

## A_POLICY

a Diffusion Policy

## POLICY

Diffusion Policy

## TASK_NAME

RoboTwin 2.0 Pick Dual Bottles

## HELDOUT_N

200

## TARGET

199

## BENCH_DEMOS

50

## DATA_LIMIT

Every training, and so every submitted policy, uses at most 1,000 demonstrations; you may collect more and choose which to train on.

## MAX_LENGTH

5x

## TASK

- **Robot and scene:** two arms (RoboTwin 2.0, the aloha-agilex robot, SAPIEN physics, `pick_dual_bottles`,
  clean scenes).
- **Task goal:** pick up both bottles, one with each arm, and lift them.
- **Success check:** the task's own `check_success()`, as in RoboTwin's evaluation.
- **Episode length:** at most RoboTwin's step limit for this task.

## POLICY_IO

- **Policy:** RoboTwin 2.0's Diffusion Policy; it sees what RoboTwin's own policies see.
- **Observations:** the head camera and both wrist cameras (320x240 RGB); the 14 measured joint positions.
- **Actions:** 14 absolute joint targets per step (left arm 6, left gripper, right arm 6, right gripper), exactly the
  action a demonstration records.

## START_CODE

Privileged code written as a GaP graph (graph-as-policy): `workflow/workflow.json` (nodes, subgraphs and the edges between them) and the Python scripts its nodes run (`workflow/scripts/`). A coding agent wrote it; its report (`reference/privileged_code_README.md`) gives its results when it was written; on this environment it succeeded on 496 of the 500 held-out scenes. Its steps are its graph nodes. `fx collect` and `fx code-check` run it on the benchmark's environment (how: `reference/privileged_code_graph.md`).

## START_DATA

50 demonstrations collected from `privileged_code/base` (successful episodes only).

## START_POLICY

1 policy trained with the official recipe on `initial` (training seed 101), checkpoints at epochs 300 and 600. Its last checkpoint (epoch 600) succeeds on **85.5%** of the 200 held-out evaluation scenes.

## REFERENCE

`privileged_code_README.md` (the initial privileged code's report), `privileged_code_graph.md` (how GaP graph privileged code is run), `data_format.md` (the layout of demos and evaluation records) and `videos.md` (contact sheets and key frames, and the cameras and objects of `fx visibility`).

## BUDGET_DEMOS

10,000

## TRAIN_UNIT

epochs

## BUDGET_TRAIN

24,000

## FULL_TRAININGS

40

## FULL_LENGTH

600

## BUDGET_SUBMISSIONS

3

## NOISE_UNITS

radians of joint target

## RECIPE

RoboTwin 2.0's Diffusion Policy (`policy/DP` with its `train.sh` settings: 600 epochs over the data
  set, a checkpoint every 300 epochs). Training length and `--steps S` count epochs.

## STEP_MEANING

a checkpoint's epoch

## INFERENCE

1..6, default 6.

## CODE_FORMS

 as another graph (a graph may read the cameras and also the simulator's state)

## COST_COLLECT

tens of seconds per episode (only successful demonstrations are kept and charged)

## COST_TRAIN

about 2.5-5 hours on one L40S GPU with 50 demos (2.6 hours on `initial`; longer demos
  take longer)

## COST_EVAL

tens of minutes
