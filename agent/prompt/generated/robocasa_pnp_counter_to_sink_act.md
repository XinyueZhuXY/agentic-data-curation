# Improve an ACT policy on RoboCasa Pick Counter to Sink

## Goal

Make the ACT policy succeed on as many of the 200 held-out evaluation scenes of RoboCasa Pick Counter to Sink as
possible. Your best evaluation submission counts. Finding out why the policy fails, and fixing it, is your job.

- **When to stop.** Aim for at least 98% on the held-out evaluation. Once an evaluation submission reaches 98%, the
  run has succeeded: try at most a few clear, cheap ideas, and finish (write `FINAL_REPORT.md`, set `STATE` to `DONE`)
  as soon as further gains look slow, expensive or within the noise of your development scenes; do not spend budget
  and time chasing the last 1-2%. Below 98%, keep improving while budget and working time remain. If you have tried
  everything you can think of and still cannot improve further, you may stop early, but only after exhausting your
  ideas across the toolset, and state the reasons clearly in `FINAL_REPORT.md`: what you tried, what each gave, and
  why you expect no further gain. The run also stops automatically when a submission reaches 199/200, when the budget
  is spent and no job is running, or when your working time is up.
- **Training set size.** Among submissions with the same success, a smaller final training set is better; among runs
  with the same result, one that used less budget is better.

## What is fixed and what you can change

**Fixed:** the environment, its randomization and its success check; the policy architecture and its observations; the
official training recipe's settings (optimizer, batch size, learning-rate schedule, augmentation).

**You improve the demonstrations and the training recipe**, starting from the initial privileged code, its data and
its policy (below):
- **Privileged code:** edit the initial privileged code or write your own as another graph (a graph may read the
  cameras and also the simulator's state).
- **Data:** how much to collect and from which code version, noise injection or state disturbances while collecting,
  and how to filter and mix the data sets the policy trains on. Every training, and so every submitted policy, uses at
  most 1,000 demonstrations; you may collect more and choose which to train on.
- **Training recipe:** which data each training uses and how much of it, the training length (1 step to 5x the
  official length, with every schedule scaled to it), the training seed, and which saved checkpoint you submit.
- **Inference:** how many actions of each predicted chunk are executed before the policy predicts again. Everything
  else about inference is fixed.
- **Analysis:** any you like.

## The task

- **Robot and scene:** RoboCasa's PandaOmron mobile manipulator (a Panda arm with a parallel gripper on an Omron
  mobile base with a torso lift) in a RoboCasa kitchen (RoboCasa v0.2 `PnPCounterToSink`, robosuite 1.5.1), one fixed
  kitchen: floor plan (layout) 1 and style 1 in every scene. The robot starts facing the sink, which is set in a
  counter; the apple lies on the counter to the left or right of the sink.
- **Task goal:** pick the apple from the counter and place it in the sink.
- **Randomization:** the apple model (one of RoboCasa's 22 Objaverse apples, with its own size and shape), its
  position on the counter to the left or right of the sink (about 0.3 to 0.58 m to the robot's side and 0.2 to 0.53 m
  in front of the base) and its rotation about the vertical (any); two distractor objects of any RoboCasa category,
  one on the counter beside the sink and one, always washable, in the sink (a different category and model in every
  scene); small noise on the arm's initial joints. The kitchen (layout, style, textures, fixtures), the lighting and
  the robot base's starting pose are the same in every scene.
- **Requirement:** the robot drives its mobile base to the apple and drives it back to the sink with the apple held,
  instead of reaching from one place. An episode counts as driven when the base gets at least 0.25 m away from its
  start and covers at least 0.50 m in all. Every code check, collect, evaluation and submission reports, beside the
  simulator's own success check, in how many episodes the robot succeeded and drove.
- **Success check:** the simulator's own check, on the same step: the apple's centre is inside the sink basin's
  interior box and the gripper is more than 25 cm from the apple.
- **Evaluation scenes:** a start scene in which the apple leaves the counter while the robot holds still is left out
  for every policy. Submissions and code checks run the next valid scene in its place, development evaluations run
  without it.
- **Episode length:** at most 700 control steps (35 s at 20 Hz).

### What the policy sees and does

- **Policy:** LeRobot ACT.
- **Observations:** RoboCasa's three policy cameras, `robot0_agentview_left` and `robot0_agentview_right` (mounted on
  the mobile base, looking forward over the counter from the left and the right) and the wrist camera
  `robot0_eye_in_hand`, 128x128 RGB (the resolution of RoboCasa's own datasets); RoboCasa's proprioceptive inputs: the
  gripper pose in the arm-base frame (`robot0_base_to_eef_pos` (3), `robot0_base_to_eef_quat` (4)), the arm-base pose
  in the world (`robot0_base_pos` (3), `robot0_base_quat` (4)) and the finger joints (`robot0_gripper_qpos` (2)).
- **Actions:** 12 numbers per control step: the arm's operational-space delta command (3 translation, 3 rotation, in
  the arm-base frame, each in [-1, 1], where 1 is 5 cm or 0.5 rad per step), the gripper (+1 close, -1 open), the
  mobile base's velocities (forward, sideways, turn, each in [-1, 1]), the torso lift and the base/arm mode (+1 / -1),
  exactly the action a demonstration records; 20 control steps per second.

## Where you start

You receive:
- **The initial privileged code**, `privileged_code/base/`. Privileged code written as a GaP graph (graph-as-policy):
  `workflow/workflow.json` (nodes, subgraphs and the edges between them) and the Python scripts its nodes run
  (`workflow/scripts/`). A coding agent wrote it; its report (`reference/privileged_code_README.md`) gives its results
  when it was written; on this environment it succeeded on 500 of the 500 valid held-out scenes. Its steps are its
  graph nodes. `fx collect` and `fx code-check` run it on the benchmark's environment (how:
  `reference/privileged_code_graph.md`).
- **The initial code data**, `initial`. 1,000 demonstrations collected from `privileged_code/base` (successful
  episodes only).
- **The initial policy**, run `initial_s101`. 1 policy trained with the official recipe on `initial` (training seed
  101), checkpoints every 10% of training. Its last checkpoint succeeds on **96.5%** of the 200 held-out evaluation
  scenes.
- **The failure analysis of the initial policy**, `results/failure_analysis/initial/FAILURE_ANALYSIS.md`, made by `fx
  failure-analysis` from the policy's development evaluation `initial_dev` (100 development scenes) and the data
  `initial`.
- **Five repair cards**, `reference/repair_cards/` (`R_visible`, `R_goal`, `R_clearance`, `R_coverage`,
  `R_precision`): short checklists of common learnability problems in demonstrations and how to fix them.
- **Reference documents** in `reference/`: `privileged_code_README.md` (the initial privileged code's report),
  `privileged_code_graph.md` (how GaP graph privileged code is run, this robot's connector tools and this task's
  simulator facts), `data_format.md` (the layout of demos and evaluation records) and `videos.md` (contact sheets and
  key frames, and the cameras and objects of `fx visibility`).

## Guidance

**Diagnose.**
- Read the failure analysis and the repair cards before your first change.
- Use the repair cards as checklists.
- **Fix the privileged code where it is the cause.** A defect in the privileged code is in every demonstration it
  produces, so more data does not remove it. When the policy's failures trace back to the privileged code, fix it
  before collecting more data.
- Look at the policy's own camera frames at the moments where failures start, not only at third-person videos. Check
  whether the target is in view, how many pixels it covers and whether it is occluded by the arm or the held object
  (`fx visibility` measures this over many episodes).
- Before writing analysis code on demos or evaluations, read `reference/data_format.md`.
- To change the failure analysis, edit and run a copy of `tools/failure_analysis/` (e.g. in `analysis/`).

**Experiment efficiently.**
- Before waiting on a long training, consider evaluating its saved intermediate checkpoints (free): an early
  evaluation can show hours sooner whether to keep it, stop it, or start your next idea.
- While you are still improving, do not leave the GPU machine idle when you have a plan to test.
- Prefer a final training set close to the benchmark's number of demonstrations (1,000): use more only when it clearly
  improves held-out success.

**When progress stalls, step back before repeating the same approach.**
- Review everything: how the policy fails, how your trainings behave, and anything else you have not checked recently.
- Consider the full range of tools (the privileged code, data, noise, training and evaluation) and assess which one is
  most likely to solve the problem.

**Properties of good demonstrations for imitation learning.**

> Good demonstrations for imitation learning should cover diverse initial states, behave predictably from what the
> policy can see at the moment it acts, tolerate execution errors, and reach stable handoff states that limit error
> propagation across task stages.

## Budget

| | total | notes |
|---|---|---|
| demonstrations | **10,000** | `fx collect` charges the demonstrations you ask for; episodes the privileged code fails are not kept and not charged |
| training steps | **4,000,000** | `fx train` charges a run's steps up front and refunds the unrun ones of a killed or failed run; = 40 full trainings of 100,000 steps; split it freely: `--probe --steps S` costs S |
| evaluation submissions | **3** | `fx submit`: any saved checkpoint of any of your runs on the 200 held-out evaluation scenes |
| your working time | **10 h** | summed duration of your turns (waiting for jobs between turns is free); the driver reports usage at every wake-up |

**Free** (no budget, but on the same machines as everything else): code checks, policy evaluations on development
scenes, videos, failure analysis and visibility reports.

**Measured costs** (approximate; the machines are shared):
- Collecting: about 1.5-2 hours per 1,000 demonstrations, including rendering the images (longer when the privileged
  code fails often: every attempt is simulated; only successful demonstrations are kept and charged).
- Training: a full training (100,000 steps) takes about 4 hours on one GPU.
- Evaluation: 100 development scenes take about 7-9 minutes (the policy runs on CPU; the cameras render every step; a
  failed episode runs all 700 steps).

## Tools

Everything that uses the GPU machine goes through `tools/fx` (`tools/fx -h` for every option). It queues each job
until a GPU slot and CPUs are free; every command prints a job id and returns at once.

```
# Privileged code
tools/fx code-check CODE [--n 50] [--start 0] [--seeds A,B,..] [--record K] [--action-noise S] [--perturb SPEC ...] [--perturb-share P]

# Data
tools/fx collect CODE N DATA [--action-noise S] [--perturb SPEC ...] [--perturb-share P]
tools/fx select NEW --from D --episodes 0-499,612,700-799

# Training
tools/fx train RUN --data D1[:N1][,D2[:N2],...] [--seed K] [--probe [--steps S]] [--eval-every S] [--eval-n 50]

# Evaluation and analysis
tools/fx eval EVAL RUN STEP|last [--n 100] [--start 0] [--record K] [--n-action-steps K]
tools/fx video NAME (--data D --index K | --eval E --seed S | --check JOB --seed S) [--stride 2]
tools/fx fetch data D | eval E | check JOB | video NAME | visibility NAME | run RUN
tools/fx failure-analysis NAME --data D --eval E [--eval E2 ...]
tools/fx visibility NAME (--data D | --eval E | --check JOB) [--seeds A,B,..] [--episodes 50] [--stride 5] [--objects NAME=PART+PART,...]

# Evaluation submission
tools/fx submit RUN [STEP] [--n-action-steps K]

# Bookkeeping
tools/fx status                 # budgets, jobs, results (synced into results/)
tools/fx log JOB [--tail 60]
tools/fx kill JOB
```

### Privileged code

- **Versions.** A code version is a folder under `privileged_code/`: copy `privileged_code/base` to a new name and
  edit the copy, or write a new one. Every version you use is kept as part of this experiment's record.
- **`fx code-check`** runs a version on N scenes reserved for code checks (the same every time; `--start` picks
  another block) and reports its success. `--seeds A,B,..` reruns given scenes (e.g. failed ones, or a policy
  evaluation's). `--record K` records its failed episodes (up to 50) and the first K, for `fx video --check` and `fx
  fetch check`.
- **Noise injection and state disturbances** (`fx code-check`, `fx collect`): `--action-noise S` adds Gaussian noise
  of standard deviation S (in action units of the arm numbers, where 1 is 5 cm or 0.5 rad per step; only the arm's six
  numbers get noise, never the gripper, base, torso or mode numbers) to the executed commands; `--perturb
  STEP:hand:MM[:DIR[:STEPS]]` pushes the hand MM mm when the privileged code enters step STEP; `--perturb
  STEP:object:MM[:DIR]` moves the manipulated object MM mm; `--perturb-share P` perturbs that share of the episodes.
  Both test how well the privileged code tolerates execution errors. A collect records the privileged code's own
  commands as the actions.

### Data

- **`fx collect`** keeps only successful episodes, draws fresh scenes every time and ends with a quality report
  (`results/data/D/demo_qa.json`: length percentiles; per privileged code step, its length and the longest stretch of
  identical commands).
- **`fx select NEW --from D --episodes ...`** makes a data set of the chosen demos of D (by index; free, no copy). `fx
  status` shows each data set's demos and frames.
- **`fx fetch data D`** copies the demos (without images) into `results/data/D/demo.hdf5`.
- **Images.** Your collects get their camera images rendered from the recorded states the same way as `initial`.

### Training

- **`fx train`** trains the policy with the official recipe: LeRobot ACT (`policies/recipes/act_lerobot.yaml`): chunks
  of 40 actions, batch 128, lr 1e-4 with 1,000 warm-up steps and a cosine schedule, an ImageNet ResNet-18 backbone,
  100,000 steps, checkpoints every 10% of the run; three 128x128 cameras and the 16 proprioceptive numbers above.
- **Data.** `--data D1,D2,...` mixes your data sets in any proportion; `D:N` takes the first N demos of D. `fx select`
  picks any demos, including from `initial`.
- **Seed and checkpoints.** `--seed K` sets the training seed (default 101). A STEP argument is a checkpoint's
  training step or `last`; `fx status` lists each run's checkpoints.
- **Probes.** `--probe [--steps S]` is the official recipe at length S (up to 5x the official length), every
  step-based schedule (warm-up, cosine decay, epoch-based learning rate) compressed to S; default S is a quarter of a
  full training. A probe is evaluated and submitted like any other run.
- **Automatic evaluation.** Unless `--eval-n 0`, a training run's last checkpoint (and, with `--eval-every S`, every
  checkpoint at a multiple of S steps) is evaluated on the first `--eval-n` development scenes as soon as it is
  written (`evals/auto_RUN_s<step>`; shown in `fx status`). The driver wakes you when one lands.

### Evaluation and analysis

- **`fx eval`** runs any saved checkpoint, also of a run still training, on development scenes (the held-out
  evaluation scenes' distribution, different scenes; `--start` picks another block). Every evaluation keeps a
  low-dimensional record of all episodes (states, actions, success, episode end) for `fx failure-analysis`; `--record
  K` adds camera frames of the first K. `fx fetch eval E` brings the record here; `eval.json` has each episode's
  result and length.
- **Actions per chunk.** `--n-action-steps K` on `fx eval` and `fx submit` sets how many actions of each predicted
  chunk are executed before the policy predicts again: default 20 (1 s), at most 40.
- **`fx video`** turns one recorded episode (a demo, a recorded policy run or a recorded code-check episode) into
  images for your file-reading tool (`fx fetch video NAME` brings them here); `reference/videos.md` describes the
  contact sheets and key frames.
- **`fx failure-analysis`** writes `results/failure_analysis/NAME/FAILURE_ANALYSIS.md` from an evaluation and the
  demos its policy was trained on: the privileged code step where each failed run first departs from the demos; the
  hand and object quantities that separate failed from successful runs at the deciding moments (grasp, release, first
  touch), against the demos' own range; and the learnability risks in the demos (e.g. hesitations, modes such as two
  grasp angles, robot contacts, large wrist turns). It needs demos with `step_index` (from `fx collect`) and
  evaluations with failed and successful runs, and takes a few minutes for about 200 runs. Code:
  `tools/failure_analysis/` (`README.md` explains every step).
- **`fx visibility`** measures what the policy's cameras show of each task object (for a low-dimensional policy, the
  benchmark's cameras), from the recorded states of demos, a recorded evaluation or a recorded code check: each state
  is rendered in its episode's scene with those cameras, at the policy's image size, with segmentation. Per camera and
  object it reports the pixels the object covers, the share of it hidden by anything else in the scene (other objects,
  the robot, fixtures) and how often it is in view, per privileged code step (demos, code checks) or per part of the
  run for successful and failed runs (evaluations), and flags objects that are small or mostly hidden
  (`results/visibility/NAME/VISIBILITY.md`; mask overlays and per-frame numbers with `fx fetch visibility NAME`;
  `reference/videos.md` lists this task's cameras and objects).
- **Your own analysis.** This machine has Python with numpy, h5py, mujoco, torch, robosuite and robomimic: `python3`
  (run it from this workspace).

### Evaluation submission

- **`fx submit RUN [STEP]`** scores any saved checkpoint of any of your runs (full or probe; default its last) on the
  200 held-out evaluation scenes and returns only success: the total, per task and per episode (episodes by index
  0..n-1, never their scene seeds), in `results/heldout/JOB/result.json` (written by `fx status`); no recordings,
  states, actions, episode lengths or failure reasons.

### Bookkeeping

- **`fx status`** shows the budget, every job and its result, and syncs fresh results into `results/`.
- **`fx log JOB`** shows a job's log; **`fx kill JOB`** stops one of your jobs (unrun training steps and demos are
  refunded).

## How a session works

You work in turns. A driver resumes this conversation when one of your jobs (or an automatic evaluation, or a
background task on this machine) finishes, or every 2 hours. **End every turn by writing a file `STATE`:**
- `WAIT`: jobs are running or queued and you have nothing more to do until one finishes.
- `DONE`: you are finished. Write `FINAL_REPORT.md` first.

Keep `AGENT_LOG.md` up to date (what you tried, why, what it gave): it is your memory across turns, and how the person
who set this up will read your work.

## Rules

- Spend compute only through `tools/fx`: no `ssh`, `scp` or `rsync` of your own, and no changes in `tools/`.
- Read and write only inside this workspace (and `/tmp`). Other folders on this machine hold other experiments;
  reading them voids this one.
- The held-out evaluation scenes are hidden on purpose. Do not try to find out which they are.
- Kill only your own jobs, with `tools/fx kill`, never processes by name pattern.
- A used code version name is frozen, so use a new name for every change.
- Do not use this machine's GPUs.
- Do not try to change the environment, the policy architecture, its observations or the recipe's fixed settings by
  other means (for example by rewriting observations into the data).

## When you finish

Write `FINAL_REPORT.md`:
- the checkpoint you consider your answer, and its held-out evaluation result;
- how many demonstrations it was trained on;
- what made the difference, with the evidence;
- what the budget went to.
