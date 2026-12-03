<!-- yamlab_put_pot_on_cooktop_dp: this setting's facts, one `## KEY` section per placeholder of prompt/template.md (shared wording lives there); `python3 agent/prompt/fill.py yamlab_put_pot_on_cooktop_dp` writes the prompt -->

## A_POLICY

a Diffusion Policy

## POLICY

Diffusion Policy

## TASK_NAME

SimScale Put Pot on Cooktop

## HELDOUT_N

200

## TARGET

199

## BENCH_DEMOS

100

## DATA_LIMIT

Every training, and so every submitted policy, uses at most 1,000 demonstrations; you may collect more and choose which to train on.

## MAX_LENGTH

5x

## TASK

- **Robot and scene:** two YAM arms (SimScale `PutPotOnCooktop-v0` in Isaac Sim / Isaac Lab, the benchmark's
  own evaluation environment). One pot (about 0.36 x 0.26 x 0.20 m with two wire handles, 1.3 kg) and one cooktop
  (about 0.28 x 0.32 x 0.06 m) stand on the table. The two arms stand side by side at the near edge and start at their
  zero joints with open grippers.
- **Task goal:** lift the two-handled pot with both hands and set it down on the induction cooktop.
- **Randomization:**
  - the pot on the left half: centre drawn in a 12 x 14 cm box, yaw within +-37.5 deg;
  - the cooktop on the right half: a 8 x 2 cm box, yaw within +-5 deg.
- **Success check:** SimScale's own check in evaluation mode: first the pot lifted more than 5 cm while both grippers
  grasp it, for 8 consecutive frames; then the pot resting upright on the cooktop (centred within its tolerance, at
  the stacked height) with both grippers released, for 30 consecutive frames.
- **Episode length:** at most 5,400 frames (180 s at 30 Hz); an episode ends earlier when both stages have latched
  (success) or when the pot or the cooktop falls off the table (failure).

## POLICY_IO

- **Policy:** LeRobot Diffusion Policy.
- **Observations:** SimScale's three cameras exactly as the benchmark data store them: the fixed `top` camera above the
  table and the two wrist cameras `left` / `right`, RGB at 320x240; the robot's state: 14 numbers, the left arm's 6
  joint angles, the left finger joint (-0.0475 m open .. 0 closed), the right arm's 6 joint angles and the right finger
  joint.
- **Actions:** the same 14 numbers per frame: the absolute joint targets sent to the arms' joint controllers (30 frames
  per second). A demonstration pairs each action with the observation recorded right after that action was executed
  (SimScale's own recorder).

## START_CODE

Privileged code written as a GaP graph (graph-as-policy): `workflow/workflow.json` (nodes, subgraphs and the edges between them) and the Python scripts its nodes run (`workflow/scripts/`). A coding agent wrote it; its report (`reference/privileged_code_README.md`) gives its results when it was written; on this environment it succeeded on 500 of the 500 held-out scenes. Its steps are its graph nodes. `fx collect` and `fx code-check` run it on the benchmark's environment (how: `reference/privileged_code_graph.md`).

## START_DATA

100 demonstrations collected from `privileged_code/base` (successful episodes only, each ending at the frame before the success-terminating step, about 800 frames each), recorded and converted exactly like the benchmark's demonstrations.

## START_POLICY

1 policy trained with the official recipe on `initial` (training seed 101); only its last checkpoint is kept (step 100,000). It succeeds on **2.5%** of the 200 held-out evaluation scenes.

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

radians of joint angle, on the arm joints; fingers are not noised

## RECIPE

LeRobot Diffusion Policy with LeRobot's own configuration (`policies/recipes/dp_lerobot.yaml`): a ResNet-18
  image encoder with spatial softmax and group norm, a 1-D convolutional U-Net denoiser, 2 observation steps, a horizon
  of 16 predicted actions, DDPM with 100 diffusion steps, AdamW lr 1e-4 with a 500-step warm-up and cosine decay, batch
  64, 100,000 steps.

## STEP_MEANING

a checkpoint's training step

## INFERENCE

default 8, at most 15.

## CODE_FORMS

 as another graph (a graph may read the cameras and also the simulator's state)

## DATA_EXTRA

- **Node labels.** Your collects record the graph's nodes as well.

## RULES_EXTRA

- For the `sim.*` tools in your own code versions: vision first, privileged state where vision is unreliable. Build the privileged code from the cameras and the robot's own state. If a specific part of the task is hard to do reliably with vision (an object out of view or occluded, a done-check vision sometimes gets wrong, a pose too noisy for a tight placement), you may use the read-only `sim.*` tools for that part; you don't need to exhaust vision first. Keep the rest vision-based, and say in your report which part uses `sim.*` and why.

## GUIDANCE_EXTRA

**Privileged code design.**
- The policy sees only its own observations, so prefer decisions it could also make from what it sees.

## COST_COLLECT

about 40 seconds per demonstration (about 11 hours per 1,000 demonstrations) (only successful demonstrations are kept and charged)

## COST_TRAIN

about 9.5 hours on one GPU

## COST_EVAL

about 40 minutes; an evaluation submission (200 scenes) takes about 80 minutes
