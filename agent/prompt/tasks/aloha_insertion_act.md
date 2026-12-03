<!-- aloha_insertion_act: this setting's facts, one `## KEY` section per placeholder of prompt/template.md (shared wording lives there); `python3 agent/prompt/fill.py aloha_insertion_act` writes the prompt -->

## A_POLICY

an ACT policy

## POLICY

ACT

## TASK_NAME

ALOHA Insertion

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

- **Robot and scene:** two ViperX arms in the ALOHA simulation of the ACT paper (the ACT repository's own
  environment, `sim_insertion_human`).
- **Task goal:** insert the red peg into the blue socket.
- **Randomization:** the peg and the socket lie on the table at random positions.
- **Success check:** the environment's own check, as ACT's evaluation scores it: reward 4 (the peg touches the pin
  inside the socket while neither the peg nor the socket touches the table) at any step.
- **Episode length:** 500 control steps (10 s at 50 Hz).

## POLICY_IO

- **Policy:** ACT, the original implementation; it sees what the official ACT sees in this task.
- **Observations:** the `top` camera image (480x640 RGB) and the 14 joint readings (`qpos`: 6 joints and the
  normalized gripper of the left arm, then of the right arm).
- **Actions:** 14 numbers per control step: absolute joint-position targets for both arms (radians) and the two
  normalized gripper targets (0 closed, 1 open), exactly the action a demonstration records; 50 control steps per
  second.

## START_CODE

Privileged code written as a GaP graph (graph-as-policy): `workflow/workflow.json` (nodes, subgraphs and the edges between them) and the Python scripts its nodes run (`workflow/scripts/`). A coding agent wrote it; its report (`reference/privileged_code_README.md`) gives its results when it was written; on this environment it succeeded on 500 of the 500 held-out scenes. Its steps are its graph nodes. `fx collect` and `fx code-check` run it on the benchmark's environment (how: `reference/privileged_code_graph.md`).

## START_DATA

50 demonstrations collected from `privileged_code/base` (successful episodes only), each 500 control steps long (after the graph's first success the arms hold their last command to the end of the episode).

## START_POLICY

1 policy trained with the official recipe on `initial` (training seed 101), checkpoints every 100 epochs, the last and the lowest-validation-loss one. Its lowest-validation-loss checkpoint (`policy_best`, the ACT repository's choice) succeeds on **37.0%** of the 200 held-out evaluation scenes.

## REFERENCE

`privileged_code_README.md` (the initial privileged code's report), `privileged_code_graph.md` (how GaP graph privileged code is run), `data_format.md` (the layout of demos and evaluation records) and `videos.md` (contact sheets and key frames, and the cameras and objects of `fx visibility`).

## BUDGET_DEMOS

10,000

## TRAIN_UNIT

epochs

## BUDGET_TRAIN

80,000

## FULL_TRAININGS

40

## FULL_LENGTH

2,000

## BUDGET_SUBMISSIONS

3

## NOISE_UNITS

radians, on the 12 arm joint targets; grippers are not noised

## RECIPE

the original ACT implementation (`imitate_episodes.py`, unmodified) with its README's command: a
  ResNet-18 backbone, a transformer with 4 encoder and 7 decoder layers, hidden size 512, feedforward 3,200, a CVAE with
  KL weight 10, chunks of 100 actions, lr 1e-5, batch 8, 2,000 epochs. It splits the episodes 80/20 into training and
  validation and keeps the checkpoint with the lowest validation loss (`policy_best`), every 100th epoch and the last.
  Training length and `--steps S` count epochs.

## STEP_MEANING

a checkpoint's epoch (every 100th, the last, and the lowest-validation-loss epoch, whose number the last line of `train.log` states)

## INFERENCE

by default ACT's temporal ensembling (a new chunk every step, overlapping predictions averaged with weights exp(-0.01 i), as in the ACT paper); `--n-action-steps K` (1..100) turns ensembling off and executes the first K actions of each chunk.

## CODE_FORMS

 as another graph (a graph may read the cameras and also the simulator's state)

## COST_COLLECT

about 10-60 seconds per episode (only successful demonstrations are kept and charged); code checks run at the same speed

## COST_TRAIN

about 25 minutes on one A100 GPU with 50 demos (more demos make each epoch longer)

## COST_EVAL

about 10-15 minutes
