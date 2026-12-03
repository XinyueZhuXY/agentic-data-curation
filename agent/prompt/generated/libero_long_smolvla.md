# Improve a SmolVLA policy on LIBERO-Long

## Goal

Make the SmolVLA policy succeed on as many of the 500 held-out evaluation scenes of LIBERO-Long as possible. Your best
evaluation submission counts. Finding out why the policy fails, and fixing it, is your job.

- **When to stop.** Aim for at least 98% on the held-out evaluation. Once an evaluation submission reaches 98%, the
  run has succeeded: try at most a few clear, cheap ideas, and finish (write `FINAL_REPORT.md`, set `STATE` to `DONE`)
  as soon as further gains look slow, expensive or within the noise of your development scenes; do not spend budget
  and time chasing the last 1-2%. Below 98%, keep improving while budget and working time remain. If you have tried
  everything you can think of and still cannot improve further, you may stop early, but only after exhausting your
  ideas across the toolset, and state the reasons clearly in `FINAL_REPORT.md`: what you tried, what each gave, and
  why you expect no further gain. The run also stops automatically when a submission reaches 498/500, when the budget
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
  and how to filter and mix the data sets the policy trains on. A training may use any number of demonstrations.
- **Training recipe:** which data each training uses and how much of it, the training length (1 step to 8x the
  official length, with every schedule scaled to it), the training seed, and which saved checkpoint you submit.
- **Inference:** how many actions of each predicted chunk are executed before the policy predicts again. Everything
  else about inference is fixed.
- **Analysis:** any you like.

## The task

- **Robot and scene:** one Panda arm in LIBERO; ten long-horizon tasks (LIBERO's `libero_10` suite), learned by one
  language-conditioned policy.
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
  reset and 3 s of settling, every task object is on its support (not below the table top - 2 cm) and within the arm's
  reach (at most 0.855 m horizontally from the robot base); invalid scenes are replaced by another valid scene of the
  same task.
- **Success check:** LIBERO's own goal predicate for the task.
- **Episode length:** at most 520 control steps (26 s at 20 Hz), after 10 settling steps with the gripper open.
- **Held-out evaluation:** 500 scenes, 50 per task, each in a newly built environment. Development episode i is task i
  mod 10.

### What the policy sees and does

- **Policy:** SmolVLA, 0.45B parameters: the SmolVLM2-500M vision-language model and a 100M-parameter action module,
  initialised from the pretrained base model `lerobot/smolvla_base`, the whole network trained. One network is trained
  on the ten tasks at once, from LIBERO-Long data only.
- **Observations:** two cameras, `image` (agentview) and `image2` (the wrist camera), 256x256 RGB (resized and padded
  to 512x512 inside the model); the task's language instruction; the hand state (8 numbers: end-effector position (3),
  axis-angle orientation (3), the two finger positions).
- **Actions:** chunks of 50 actions; each action is 7 numbers: the arm's operational-space delta command (3
  translation, 3 rotation, each in [-1, 1], where 1 is 5 cm or 0.5 rad per step) and the gripper command (+1 closes,
  -1 opens), exactly the action a demonstration records; 20 control steps per second.

## Where you start

You receive:
- **The initial privileged code**, `privileged_code/base/`. Ten programs of privileged code, one per task (`t0/` ..
  `t9/`), each written as a GaP graph (graph-as-policy): `workflow/workflow.json` (nodes, subgraphs and the edges
  between them) and the Python scripts its nodes run (`workflow/scripts/`). A coding agent wrote each; their report
  (`reference/privileged_code_README.md`) gives their results when they were written; on this environment each
  succeeded on at least 98% of the 500 held-out scenes of its task (task 0..9: 500, 492, 500, 498, 500, 500, 492, 499,
  500, 497 of 500). Their steps are their graph nodes. `fx collect` and `fx code-check` run them on the benchmark's
  environment (how: `reference/privileged_code_graph.md`).
- **The initial code data**, `initial`. 379 demonstrations collected from `privileged_code/base` (successful episodes
  only), the official per-task counts (task 0..9: 33, 49, 41, 35, 38, 41, 36, 43, 29, 34). The frames a demonstration
  records are exactly the frames the evaluation shows the policy.
- **The initial policy**, run `initial_s101`. 1 policy trained with the official recipe on `initial` (training seed
  101), checkpoints every 10% of training. Its last checkpoint succeeds on **33.4%** of the 500 held-out evaluation
  scenes.
- **The failure analysis of the initial policy**, `results/failure_analysis/initial/FAILURE_ANALYSIS.md`, made by `fx
  failure-analysis` from the policy's development evaluation `initial_dev` (100 development scenes) and the data
  `initial`.
- **Five repair cards**, `reference/repair_cards/` (`R_visible`, `R_goal`, `R_clearance`, `R_coverage`,
  `R_precision`): short checklists of common learnability problems in demonstrations and how to fix them.
- **Reference documents** in `reference/`: `privileged_code_README.md` (the initial privileged code's report),
  `privileged_code_graph.md` (how GaP graph privileged code is run), `data_format.md` (the layout of demos and
  evaluation records) and `videos.md` (contact sheets and key frames, and the cameras and objects of `fx visibility`).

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
- Prefer a final training set close to the benchmark's number of demonstrations (379): use more only when it clearly
  improves held-out success.

**When progress stalls, step back before repeating the same approach.**
- Review everything: how the policy fails, how your trainings behave, and anything else you have not checked recently.
- Consider the full range of tools (the privileged code, data, noise, training and evaluation) and assess which one is
  most likely to solve the problem.

**Work per task.**
- The suite score is the average of the ten tasks, so each task's success counts equally, and each task has its own
  privileged code you can fix independently. Track development success per task (evaluations and failure analysis
  report it), and work on the weakest tasks one by one: diagnose each failing task, fix its privileged code or its
  data, check it, and re-collect only that task. A plateau of the overall mean is not a reason to stop while some
  tasks remain far below the others.

**Properties of good demonstrations for imitation learning.**

> Good demonstrations for imitation learning should cover diverse initial states, behave predictably from what the
> policy can see at the moment it acts, tolerate execution errors, and reach stable handoff states that limit error
> propagation across task stages.

## Budget

| | total | notes |
|---|---|---|
| demonstrations | **20,000** | `fx collect` charges the demonstrations you ask for; episodes the privileged code fails are not kept and not charged |
| training steps | **4,000,000** | `fx train` charges a run's steps up front and refunds the unrun ones of a killed or failed run; = 160 full trainings of 25,000 steps; split it freely: `--probe --steps S` costs S |
| evaluation submissions | **5** | `fx submit`: any saved checkpoint of any of your runs on the 500 held-out evaluation scenes |
| your working time | **10 h** | summed duration of your turns (waiting for jobs between turns is free); the driver reports usage at every wake-up |

**Free** (no budget, but on the same machines as everything else): code checks, policy evaluations on development
scenes, videos, failure analysis and visibility reports.

**Measured costs** (approximate; the machines are shared):
- Collecting: about 1-4 minutes per episode (only successful demonstrations are kept and charged).
- Training: a full training (25,000 steps) takes about 5 hours on one GPU.
- Evaluation: 100 development scenes take about half an hour; an evaluation submission (500 scenes) takes a few hours.
- Up to four trainings run at once (two GPUs on the GPU machine, two on a second machine that `fx train` uses
  transparently).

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
  of standard deviation S (in action units, where 1 is 5 cm or 0.5 rad per step) to the executed commands; `--perturb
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
- **Multi-task data.** A privileged code folder holds one program per task, `t0/` .. `t9/` (each a GaP graph folder,
  `workflow/`). `fx collect CODE N DATA` collects from every task folder present: N demos split over those tasks in
  proportion to the official per-task counts (a folder with only `t8/` collects N demos of task 8), each task from its
  own scenes; `fx code-check CODE --n N` likewise. To work on some tasks only, make a privileged code folder with just
  those `tK/` folders. Data sets record each demo's `task_id`.

### Training

- **`fx train`** trains the policy with the official recipe: SmolVLA's official LIBERO recipe
  (`policies/recipes/smolvla_libero.yaml`, the training configuration of LeRobot's published
  `lerobot/smolvla_libero`): initialised from `lerobot/smolvla_base`, the whole network trained, flow matching, chunks
  of 50 actions, AdamW lr 1e-4 with a 1,000-step warm-up and cosine decay to 2.5e-6, batch 32, 25,000 steps, no image
  augmentation, checkpoints every 10% of the run.
- **Data.** `--data D1,D2,...` mixes your data sets in any proportion; `D:N` takes the first N demos of D. `fx select`
  picks any demos, including from `initial`.
- **Seed and checkpoints.** `--seed K` sets the training seed (default 101). A STEP argument is a checkpoint's
  training step or `last`; `fx status` lists each run's checkpoints.
- **Probes.** `--probe [--steps S]` is the official recipe at length S (up to 8x the official length), every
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
  chunk are executed before the policy predicts again: default 1 (the policy predicts a 50-action chunk and executes
  its first action, as the published SmolVLA LIBERO checkpoint is configured), at most 50. Evaluations with K = 1 are
  slower, since the policy runs at every step.
- **`fx video`** turns one recorded episode (a demo, a recorded policy run or a recorded code-check episode) into
  images for your file-reading tool (`fx fetch video NAME` brings them here); `reference/videos.md` describes the
  contact sheets and key frames.
- **`fx failure-analysis`** writes `results/failure_analysis/NAME/FAILURE_ANALYSIS.md` from an evaluation and the
  demos its policy was trained on: the privileged code step where each failed run first departs from the demos; the
  hand and object quantities that separate failed from successful runs at the deciding moments (grasp, release, first
  touch), against the demos' own range; and the learnability risks in the demos (e.g. hesitations, modes such as two
  grasp angles, robot contacts, large wrist turns). It needs demos with `step_index` (from `fx collect`) and
  evaluations with failed and successful runs, and takes a few minutes for about 200 runs. It runs one analysis per
  task (each task's privileged code has its own nodes) on the tasks that have both demos in the data set and runs in
  the evaluations; `FAILURE_ANALYSIS.md` has one section per task. Code: `tools/failure_analysis/` (`README.md`
  explains every step).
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
  500 held-out evaluation scenes and returns only success: the total, per task and per episode (episodes by index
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
