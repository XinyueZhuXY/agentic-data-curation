<!-- robotwin_5task_pi05: this setting's facts, one `## KEY` section per placeholder of prompt/template.md (shared wording lives there); `python3 agent/prompt/fill.py robotwin_5task_pi05` writes the prompt -->

## A_POLICY

a π0.5 policy

## POLICY

π0.5

## TASK_NAME

RoboTwin 2.0 (five tasks)

## HELDOUT_N

250

## TARGET

249

## BENCH_DEMOS

250

## DATA_LIMIT

A training may use any number of demonstrations.

## MAX_LENGTH

8x

## TASK

- **Robot and scene:** RoboTwin 2.0, five two-arm tasks at once (the aloha-agilex robot: two 6-joint arms with
  parallel grippers; SAPIEN physics; clean scenes: a clean table, no distractors), learned by one language-conditioned
  policy; only the instruction tells the tasks apart.
- **Task goal:** task ids (`task_id`, this order):
  - 0 **click_bell** (press the bell's top with the nearer arm)
  - 1 **turn_switch** (flip the switch)
  - 2 **move_can_pot** (move the can next to the pot)
  - 3 **pick_dual_bottles** (pick up and lift both bottles, one per arm)
  - 4 **blocks_ranking_size** (line up three blocks from largest to smallest)
- **Randomization:** object models, colours, sizes, poses and which arm acts vary per scene.
- **Success check:** the task's own `check_success()`, checked every step as RoboTwin's evaluation does.
- **Episode length:** at most RoboTwin's step limit for the task.
- **Held-out evaluation:** 250 episodes, 50 scenes per task, each with one of the task's unseen-instruction templates;
  the score is the success over all 250 (and per task). Only scenes RoboTwin's own privileged code solves are used.
- **Development scenes:** 50 more per task, drawn the same way (`fx eval --n N --start S`: episode i of the block goes
  to task i mod 5, scene i div 5).

## POLICY_IO

- **Policy:** π0.5, about 3B parameters: a PaliGemma vision-language model with a Gemma 2B language model and
  a 300M-parameter action module that generates actions by flow matching, pretrained by Physical Intelligence (`pi05_base`).
- **Observations:** three cameras (the head camera and the two wrist cameras, 640x480 JPEG frames resized with padding
  to 224x224); the robot state (14 numbers: per arm 6 joint angles and the gripper opening); the instruction.
- **Actions:** chunks of 50 actions of 14 numbers, absolute joint targets in the same layout (the label of frame t is
  the measured joint state at frame t+1, as in RoboTwin's data).

## START_CODE

Five programs of privileged code, one per task (`click_bell/` .. `blocks_ranking_size/`), each written as a GaP graph (graph-as-policy): `workflow/workflow.json` (nodes, subgraphs and the edges between them) and the Python scripts its nodes run (`workflow/scripts/`). A coding agent wrote each; its report (`reference/gap/<task>/REPORT.md`) gives its results when it was written; on this environment each succeeded on at least 98% of the 500 held-out scenes of its task (98.6%-100%; table: `reference/privileged_code_README.md`). Their steps are their graph nodes. `fx collect` and `fx code-check` run them on the benchmark's environment (how: `reference/privileged_code_graph.md`).

## START_DATA

250 demonstrations, 50 per task, collected from `privileged_code/base` (successful episodes that also passed a replay check), laid out exactly like RoboTwin's own data (with RoboTwin's generated instructions).

## START_POLICY

1 policy trained with the official recipe on `initial` (training seed 101); only its last checkpoint is kept (step 40,000). Its last checkpoint succeeds on **82.8%** of the 250 held-out evaluation scenes.

## REFERENCE

`privileged_code_README.md` (the initial privileged code's report), `privileged_code_graph.md` (how GaP graph privileged code is run), `data_format.md` (the layout of demos and evaluation records) and `videos.md` (contact sheets and key frames, and the cameras and objects of `fx visibility`); `gap/<task>/REPORT.md` holds each privileged code author's report.

## GUIDANCE_EXTRA

**Work per task.**
- The suite score is the average of the five tasks, so each task's success counts equally, and each task has its own privileged code you can fix independently. Track development success per task (evaluations and failure analysis report it), and work on the weakest tasks one by one: diagnose each failing task, fix its privileged code or its data, check it, and re-collect only that task. A plateau of the overall mean is not a reason to stop while some tasks remain far below the others.

**Privileged code design.**
- The policy sees only its own observations, so prefer decisions it could also make from what it sees.

## BUDGET_DEMOS

20,000

## TRAIN_UNIT

steps

## BUDGET_TRAIN

4,000,000

## FULL_TRAININGS

100

## FULL_LENGTH

40,000

## BUDGET_SUBMISSIONS

5

## NOISE_UNITS

radians of joint target

## DATA_EXTRA

- **Multi-task data.** Data sets record each demo's `task` and `task_id`. A training set may leave tasks out
  or weight them (more demos of a task) as you like.

## RECIPE

RoboTwin 2.0's π0.5 (`policy/pi05`, configuration `pi05_aloha_full_base`, initialised from `pi05_base`):
  a full fine-tune, every weight of the PaliGemma model (gemma_2b) and the action module (gemma_300m) trained; batch 64
  over 4 H200 GPUs, 40,000 steps, AdamW with gradient clipping, learning rate warmed up over 1,333 steps to 2.5e-5 then
  cosine-decayed to 2.5e-6, an EMA of the weights (0.99), chunks of 50 actions; inputs and actions normalized by the
  training data's statistics (recomputed for every training set). The data pass through RoboTwin's own pipeline (three
  cameras at 640x480, state = joints, label = next joint state, one of the episode's generated instructions per
  episode, then RoboTwin's LeRobot conversion).

## TRAIN_DATA_EXTRA

 Here `D:N` takes the first N demos of each task of D; `D@task1+task2` takes only those
  tasks of D; both combine (`D:20@click_bell`).

## STEP_MEANING

a checkpoint's training step

## INFERENCE

default 50 (RoboTwin's deployment executes the whole chunk), 1..50.

## WITHOUT

record auto_eval

## CODE_FORMS

 as another graph (a graph may read the cameras and also the simulator's state)

## RULES_EXTRA

- For any privileged code graph you write or edit: vision first, privileged state where vision is unreliable. Build the privileged code from the cameras and the robot's own state. If a specific part of the task is hard to do reliably with vision (an object out of view or occluded, a done-check vision sometimes gets wrong, a pose too noisy for a tight placement), you may use the read-only `sim.*` tools for that part; you don't need to exhaust vision first. Keep the rest vision-based, and say in your report which part uses `sim.*` and why.
- Ask in your log if you plan to collect beyond the disk room for new demos (see Measured costs).

## COST_COLLECT

about 0.5-2 minutes per episode depending on the task (only successful demonstrations are kept and charged)

## COST_TRAIN

about 9-9.5 hours on 4 H200 GPUs of a separate training machine, including its data build

## COST_EVAL

about 1-1.5 hours; an evaluation submission (250 scenes) takes about 3 hours

## COST_EXTRA

- One training runs at a time, and only its final checkpoint is kept.
- Collects, code checks and evaluations take turns on the GPU machine's one simulation GPU (an evaluation holds it
  alone).
- Disk: there is room for about 3,000-4,000 more demos on the GPU machine; data sets cannot be deleted.
