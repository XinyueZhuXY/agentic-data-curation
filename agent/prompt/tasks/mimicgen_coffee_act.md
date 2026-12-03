<!-- mimicgen_coffee_act: this setting's facts, one `## KEY` section per placeholder of prompt/template.md (shared wording lives there); `python3 agent/prompt/fill.py mimicgen_coffee_act` writes the prompt -->

## A_POLICY

an ACT policy

## POLICY

ACT

## TASK_NAME

MimicGen Coffee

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

- **Robot and scene:** one Panda arm (robosuite / MimicGen `Coffee_D1`).
- **Task goal:** pick up the coffee pod, put it into the machine's pod holder and close the lid.
- **Success check:** the simulator's own check (pod in the holder and lid closed on the same step).
- **Episode length:** at most 400 control steps (20 s at 20 Hz).

## POLICY_IO

- **Policy:** LeRobot ACT.
- **Observations:** two cameras, `agentview` and the wrist camera `robot0_eye_in_hand`, 224x224 RGB; the hand pose and gripper (`robot0_eef_pos` (3), `robot0_eef_quat` (4), `robot0_gripper_qpos` (2)).
- **Actions:** 7 numbers per control step: the arm's operational-space delta command (3 translation, 3 rotation, each in [-1, 1], where 1 is 5 cm or 0.5 rad per step) and the gripper command (+1 closes, -1 opens), exactly the action a demonstration records; 20 control steps per second.

## START_CODE

Privileged code written as a GaP graph (graph-as-policy): `workflow/workflow.json` (nodes, subgraphs and the edges between them) and the Python scripts its nodes run (`workflow/scripts/`). A coding agent wrote it; its report (`reference/privileged_code_README.md`) gives its results when it was written; on this environment it succeeded on 493 of the 500 held-out scenes. Its steps are its graph nodes. `fx collect` and `fx code-check` run it on the benchmark's environment (how: `reference/privileged_code_graph.md`).

## START_DATA

1,000 demonstrations collected from `privileged_code/base` (successful episodes only).

## START_POLICY

1 policy trained with the official recipe on `initial` (training seed 101), checkpoints every 10% of training. Its last checkpoint succeeds on **42.5%** of the 200 held-out evaluation scenes.

## REFERENCE

`privileged_code_README.md` (the initial privileged code's report), `privileged_code_graph.md` (how GaP graph privileged code is run), `scripted_privileged_code.md` (the interface of scripted privileged code, this task's privileged state and action space, and optional helpers), `data_format.md` (the layout of demos and evaluation records) and `videos.md` (contact sheets and key frames, and the cameras and objects of `fx visibility`).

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

in action units, where 1 is 5 cm or 0.5 rad per step

## RECIPE

LeRobot ACT (`policies/recipes/act_lerobot.yaml`): chunks of 40 actions, batch 128, lr 1e-4 with 1,000 warm-up steps and a cosine schedule, an ImageNet ResNet-18 backbone, 9.8M parameters, 100,000 steps, checkpoints every 10% of the
  run.

## STEP_MEANING

a checkpoint's training step

## INFERENCE

default 20 (1 s), at most 40.

## CODE_FORMS

 as another graph (a graph may read the cameras and also the simulator's state)

## DATA_EXTRA

- **Images.** Your collects get their camera images rendered from the recorded states the same way as `initial`.

## COST_COLLECT

no measured time (only successful demonstrations are kept and charged); each collect is rendered and converted to a LeRobot data set before it can be trained on

## COST_TRAIN

many hours on one GPU

## COST_EVAL

tens of minutes
