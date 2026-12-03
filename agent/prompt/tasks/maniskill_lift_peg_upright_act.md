<!-- maniskill_lift_peg_upright_act: this setting's facts, one `## KEY` section per placeholder of prompt/template.md (shared wording lives there); `python3 agent/prompt/fill.py maniskill_lift_peg_upright_act` writes the prompt -->

## A_POLICY

an ACT policy

## POLICY

ACT

## TASK_NAME

ManiSkill3 LiftPegUpright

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

- **Robot and scene:** one Panda arm without a wrist camera (ManiSkill3 `LiftPegUpright-v1`, CPU physics); a
  peg lies flat on the table (a 24 cm x 5 cm x 5 cm bar, one half red, the other half blue).
- **Task goal:** pick up the peg and stand it upright on one of its ends on the table.
- **Randomization:** the peg always lies with its long axis pointing away from the robot; its position (a point of a
  20 x 20 cm square in front of the robot) and the robot's starting joints (small noise) differ from scene to scene.
- **Success check:** ManiSkill's own check (the peg's long axis within 0.08 rad of vertical and its centre
  0.12 m ± 5 mm above the table, i.e. standing on either end on the table) at any step of the episode.
- **Episode length:** 100 control steps (5 s at 20 Hz).

## POLICY_IO

- **Policy:** LeRobot ACT.
- **Observations:** one camera, the fixed `base_camera` (in front of the table, 0.6 m up, looking back at the table
  and the robot), at its native 128x128 RGB (no resizing or cropping); the robot's state: joint positions (9: 7 arm
  joints and 2 fingers), joint velocities (9) and the TCP pose (7: position and quaternion).
- **Actions:** 7 numbers per control step: ManiSkill's normalized `pd_ee_delta_pose` command, a target offset of the
  hand in the robot base frame (3 translation, each in [-1, 1], where 1 is 0.1 m; 3 rotation, where 1 is 0.1 rad) and
  the gripper (+1 open, -1 closed), exactly the action a demonstration records; 20 control steps per second.

## START_CODE

Privileged code written as a GaP graph (graph-as-policy): `workflow/workflow.json` (nodes, subgraphs and the edges between them) and the Python scripts its nodes run (`workflow/scripts/`). A coding agent wrote it; its report (`reference/privileged_code_README.md`) gives its results when it was written; on this environment it succeeded on 497 of the 500 held-out scenes. Its steps are its graph nodes. `fx collect` and `fx code-check` run it on the benchmark's environment (how: `reference/privileged_code_graph.md`).

## START_DATA

1,000 demonstrations collected from `privileged_code/base` (successful episodes only, each ending at its first successful step). They were recorded without node labels, so failure analysis splits them into steps at the gripper's close and open events. The policy's camera frames and state of every demo are rendered from the recorded simulator states in the policy's own environment.

## START_POLICY

1 policy trained with the official recipe on `initial` (training seed 101), checkpoints every 10% of training. Its last checkpoint succeeds on **97.0%** of the 200 held-out evaluation scenes.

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

of the normalized `pd_ee_delta_pose` command, where 1 is 0.1 m or 0.1 rad

## RECIPE

LeRobot ACT (`policies/recipes/act_lerobot.yaml`): chunks of 40 actions, batch 128, lr 1e-4 with 1,000 warm-up steps and a cosine schedule, an ImageNet ResNet-18 backbone at lr 1e-5, LeRobot's image augmentation, 100,000 steps,
  checkpoints every 10% of the run.

## STEP_MEANING

a checkpoint's training step

## INFERENCE

default 20 (1 s), at most 40.

## CODE_FORMS

 as another graph (a graph may read the cameras and also the simulator's state)

## DATA_EXTRA

- **Node labels.** Your collects record the graph's nodes.

## COST_COLLECT

about 40-70 seconds per episode (only successful demonstrations are kept and charged)

## COST_TRAIN

about 2.5 hours on one GPU

## COST_EVAL

about 2-3 minutes
