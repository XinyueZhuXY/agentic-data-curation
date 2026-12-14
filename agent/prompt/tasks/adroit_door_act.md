<!-- adroit_door_act: this setting's facts, one `## KEY` section per placeholder of prompt/template.md (shared wording lives there); `python3 agent/prompt/fill.py adroit_door_act` writes the prompt -->

## A_POLICY

an ACT policy

## POLICY

ACT

## TASK_NAME

Adroit Door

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

- **Robot and scene:** the ADROIT hand, a 24-joint Shadow hand on a floating arm (a forearm that slides along its own
  axis and rotates about three axes at its base, then two wrist joints), in front of a wooden door in a red frame on a
  table (Gymnasium-Robotics `AdroitHandDoor-v1`, the D4RL / DAPG door task; MuJoCo 3.17). The door is held shut by a
  latch that only a lever handle on its front can undo: the handle must be turned down by about 1.25 rad (its range is 0
  to 1.8 rad) before the door can swing. The door opens towards the hand, about a hinge on the frame's right post.
- **Task goal:** undo the latch and swing the door open.
- **Randomization:** the position of the door's frame (x in [-0.30, -0.20] m, y in [0.25, 0.35] m, z in [0.252,
  0.35] m, uniformly); the hand always starts in the same pose (every joint at 0).
- **Success check:** the simulator's own check (the environment's `goal_achieved`), on any step: the door's hinge angle
  is at least 1.35 rad (its range is 0 to 1.57 rad). The episode ends at the first successful step.
- **Episode length:** at most 200 control steps (2 s at 100 Hz), the environment's registered episode length.

## POLICY_IO

- **Policy:** LeRobot ACT.
- **Observations:** two cameras of the scene, `vil_camera` (behind and above the hand, the whole door and table in
  view) and `fixed` (closer, the same direction: the hand, the handle and the lower part of the door), 224x224 RGB; the
  robot's 28 joint positions `hand_qpos` (arm 4, wrist 2, fingers 22, in the action's order). There is no wrist
  camera.
- **Actions:** 28 numbers per control step: absolute position targets for the 28 actuated joints (arm: forearm slide,
  three forearm rotations; wrist: two joints; fingers: 22 joints), each normalised to [-1, 1] over the actuator's range
  (the environment maps -1..1 to the range and clips), exactly the action a demonstration records; 100 control steps
  per second.

## START_CODE

Privileged code written as a GaP graph (graph-as-policy): `workflow/workflow.json` (nodes, subgraphs and the edges between them) and the Python scripts its nodes run (`workflow/scripts/`). A coding agent wrote it; its report (`reference/privileged_code_README.md`) gives its results when it was written; on this environment it succeeded on 454 of the 500 held-out scenes. Its steps are its graph nodes. `fx collect` and `fx code-check` run it on the benchmark's environment (how: `reference/privileged_code_graph.md`).

## START_DATA

1,000 demonstrations collected from `privileged_code/base` (successful episodes only).

## START_POLICY

1 policy trained with the official recipe on `initial` (training seed 101), checkpoints every 10% of training. Its last checkpoint succeeds on **94.0%** of the 200 held-out evaluation scenes.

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

in action units, on all 28 numbers (arm, wrist and fingers), where every number is a joint target normalised to [-1, 1] over its actuator's range, so 0.1 is 5% of that range

## RECIPE

LeRobot ACT (`policies/recipes/act_lerobot.yaml`): chunks of 40 actions, batch 128, lr 1e-4 with 1,000 warm-up steps and a cosine schedule, an ImageNet ResNet-18 backbone, 100,000 steps, checkpoints every 10% of the run; two 224x224 cameras and the 28 joint positions above.

## STEP_MEANING

a checkpoint's training step

## INFERENCE

default 20 (0.2 s), at most 40.

## CODE_FORMS

 as another graph (a graph may read the cameras and also the simulator's state)

## DATA_EXTRA

- **Images.** Your collects get their camera images rendered from the recorded states the same way as `initial`.

## CODE_EXTRA

- On this task `--perturb` takes only `STEP:hand:MM[:DIR[:STEPS]]`, because the scene has no movable object.

## COST_COLLECT

about 0.2-0.5 hours per 1,000 demonstrations, including rendering the images (longer when the privileged code fails often: every attempt is simulated; only successful demonstrations are kept and charged)

## COST_TRAIN

about 4-5 hours on one GPU

## COST_EVAL

about 1 minute (the policy runs on CPU; the cameras render every step)
