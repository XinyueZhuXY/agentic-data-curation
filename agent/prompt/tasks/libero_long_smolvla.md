<!-- libero_long_smolvla: this setting's facts, one `## KEY` section per placeholder of prompt/template.md (shared wording lives there); `python3 agent/prompt/fill.py libero_long_smolvla` writes the prompt -->

## A_POLICY

a SmolVLA policy

## POLICY

SmolVLA

## TASK_NAME

LIBERO-Long

## HELDOUT_N

500

## TARGET

498

## BENCH_DEMOS

379

## DATA_LIMIT

A training may use any number of demonstrations.

## MAX_LENGTH

8x

## TASK

- **Robot and scene:** one Panda arm in LIBERO; ten long-horizon tasks (LIBERO's `libero_10` suite),
  learned by one language-conditioned policy.
- **Task goal:** task k (0..9, LIBERO's official order):
  - 0 put both the alphabet soup and the tomato sauce in the basket
  - 1 put both the cream cheese box and the butter in the basket
  - 2 turn on the stove and put the moka pot on it
  - 3 put the black bowl in the bottom drawer of the cabinet and close it
  - 4 put the white mug on the left plate and put the yellow and white mug on the right plate
  - 5 pick up the book and place it in the back compartment of the caddy
  - 6 put the white mug on the plate and put the chocolate pudding to the right of the plate
  - 7 put both the alphabet soup and the cream cheese box in the basket
  - 8 put both moka pots on the stove
  - 9 put the yellow and white mug in the microwave and close it
- **Randomization:** every scene is drawn from LIBERO's own scene sampler for its task. A scene is valid when, after
  reset and 3 s of settling, every task object is on its support (not below the table top - 2 cm) and within the
  arm's reach (at most 0.855 m horizontally from the robot base); invalid scenes are replaced by another valid scene
  of the same task.
- **Success check:** LIBERO's own goal predicate for the task.
- **Episode length:** at most 520 control steps (26 s at 20 Hz), after 10 settling steps with the gripper open.
- **Held-out evaluation:** 500 scenes, 50 per task, each in a newly built environment. Development episode i is task
  i mod 10.

## POLICY_IO

- **Policy:** SmolVLA, 0.45B parameters: the SmolVLM2-500M vision-language model and a 100M-parameter action
  module, initialised from the pretrained base model `lerobot/smolvla_base`, the whole network trained. One network is
  trained on the ten tasks at once, from LIBERO-Long data only.
- **Observations:** two cameras, `image` (agentview) and `image2` (the wrist camera), 256x256 RGB (resized and padded
  to 512x512 inside the model); the task's language instruction; the hand state (8 numbers: end-effector position (3),
  axis-angle orientation (3), the two finger positions).
- **Actions:** chunks of 50 actions; each action is 7 numbers: the arm's operational-space delta command (3
  translation, 3 rotation, each in [-1, 1], where 1 is 5 cm or 0.5 rad per step) and the gripper command (+1 closes,
  -1 opens), exactly the action a demonstration records; 20 control steps per second.

## START_CODE

Ten programs of privileged code, one per task (`t0/` .. `t9/`), each written as a GaP graph (graph-as-policy): `workflow/workflow.json` (nodes, subgraphs and the edges between them) and the Python scripts its nodes run (`workflow/scripts/`). A coding agent wrote each; their report (`reference/privileged_code_README.md`) gives their results when they were written; on this environment each succeeded on at least 98% of the 500 held-out scenes of its task (task 0..9: 500, 492, 500, 498, 500, 500, 492, 499, 500, 497 of 500). Their steps are their graph nodes. `fx collect` and `fx code-check` run them on the benchmark's environment (how: `reference/privileged_code_graph.md`).

## START_DATA

379 demonstrations collected from `privileged_code/base` (successful episodes only), the official per-task counts (task 0..9: 33, 49, 41, 35, 38, 41, 36, 43, 29, 34). The frames a demonstration records are exactly the frames the evaluation shows the policy.

## START_POLICY

1 policy trained with the official recipe on `initial` (training seed 101), checkpoints every 10% of training. Its last checkpoint succeeds on **33.4%** of the 500 held-out evaluation scenes.

## REFERENCE

`privileged_code_README.md` (the initial privileged code's report), `privileged_code_graph.md` (how GaP graph privileged code is run), `data_format.md` (the layout of demos and evaluation records) and `videos.md` (contact sheets and key frames, and the cameras and objects of `fx visibility`).

## GUIDANCE_EXTRA

**Work per task.**
- The suite score is the average of the ten tasks, so each task's success counts equally, and each task has its own privileged code you can fix independently. Track development success per task (evaluations and failure analysis report it), and work on the weakest tasks one by one: diagnose each failing task, fix its privileged code or its data, check it, and re-collect only that task. A plateau of the overall mean is not a reason to stop while some tasks remain far below the others.

## BUDGET_DEMOS

20,000

## TRAIN_UNIT

steps

## BUDGET_TRAIN

4,000,000

## FULL_TRAININGS

160

## FULL_LENGTH

25,000

## BUDGET_SUBMISSIONS

5

## NOISE_UNITS

in action units, where 1 is 5 cm or 0.5 rad per step

## DATA_EXTRA

- **Multi-task data.** A privileged code folder holds one program per task, `t0/` .. `t9/` (each a
  GaP graph folder, `workflow/`). `fx collect CODE N DATA` collects from every task folder present: N demos split over
  those tasks in proportion to the official per-task counts (a folder with only `t8/` collects N demos of task 8), each
  task from its own scenes; `fx code-check CODE --n N` likewise. To work on some tasks only, make a privileged code
  folder with just those `tK/` folders. Data sets record each demo's `task_id`.

## RECIPE

SmolVLA's official LIBERO recipe (`policies/recipes/smolvla_libero.yaml`, the training configuration of LeRobot's
  published `lerobot/smolvla_libero`): initialised from `lerobot/smolvla_base`, the whole network trained, flow
  matching, chunks of 50 actions, AdamW lr 1e-4 with a 1,000-step warm-up and cosine decay to 2.5e-6, batch 32, 25,000
  steps, no image augmentation, checkpoints every 10% of the run.

## STEP_MEANING

a checkpoint's training step

## INFERENCE

default 1 (the policy predicts a 50-action chunk and executes its first action, as the published SmolVLA LIBERO checkpoint is configured), at most 50. Evaluations with K = 1 are slower, since the policy runs at every step.

## FA_EXTRA

 It runs one analysis per task (each task's privileged code has its own nodes) on the tasks that have both demos in the data set and runs in the evaluations; `FAILURE_ANALYSIS.md` has one section per task.

## CODE_FORMS

 as another graph (a graph may read the cameras and also the simulator's state)

## COST_COLLECT

about 1-4 minutes per episode (only successful demonstrations are kept and charged)

## COST_TRAIN

about 5 hours on one GPU

## COST_EVAL

about half an hour; an evaluation submission (500 scenes) takes a few hours

## COST_EXTRA

- Up to four trainings run at once (two GPUs on the GPU machine, two on a second machine that `fx train` uses
  transparently).
