# Validation

What was run on this release, with graph-as-policy pinned at `4052ff1f02a5225d39679b270aacf66421c339eb` (the
dependency in `pyproject.toml`). Smoke checks use 2 episodes or a few training steps; they show that each path runs
end to end, not policy quality (a policy trained for 200 steps on 2 demonstrations is expected to score 0).
Host types: *CPU* = no GPU used; *1 GPU* = one NVIDIA GPU (L40S / H100 class), one process at a time.

## Static checks (no simulator)

| Check | Command | Host | Result |
|---|---|---|---|
| install with pinned GaP in a fresh venv | `uv venv -p 3.10 && uv pip install -e .` | CPU | pass |
| every released program (51 graphs, 3 scripted) loads and validates | `python tests/check_programs.py` | CPU | pass, 0 errors |
| sim_adapters modules and every task file import / load | `python -c "import sim_adapters.workspace, sim_adapters.rollout"` | CPU | pass |
| dry runs of every entry point | `scripts/{collect,train,eval,write_initial_code,improve,check_env}.py --dry-run` | CPU | pass |
| prompt templates fill for all settings | `python agent/prompt/check_prompts.py` | CPU | 11/11 pass |

## Per setting (1 GPU)

| Setting | Collect, final code | Collect, initial code | Train (few steps) | Evaluate (2 dev scenes) | check_env reference |
|---|---|---|---|---|---|
| `robomimic_square_bcrnn` | pass (scripted) | pass (GaP) | pass | pass | written |
| `mimicgen_three_piece_assembly_bctransformer` | pass (scripted) | pass (GaP, privileged `sim.*` tools) | pass | pass | written, re-check pass |
| `mimicgen_kitchen_dp` | pass (GaP) | pass (GaP) | pass | pass | written |
| `mimicgen_coffee_act` | pass (scripted) | pass (GaP) | pass | pass | written |
| `aloha_insertion_act` | pass (GaP) | pass (GaP) | pass | pass | written, re-check pass (identical) |
| `robotwin_pick_dual_bottles_dp` | pass (GaP) | pass (GaP) | pass (6 demos; 2 give no full batch) | pass | written, re-check pass |
| `maniskill_lift_peg_upright_act` | pass (GaP) | pass (GaP) | pass (6 demos; 2 give no full batch) | pass | written, re-check pass |
| `libero_long_smolvla` | pass (GaP, 1 of 2 scenes solved) | | pass | pass | written (fresh environment), re-check pass (identical) |
| `yamlab_put_pot_on_cooktop_dp` | pass (GaP) | | pass | pass | written, re-check pass (fresh environment) |
| `vabar_scissor_hanging_act` | pass (VABAR's GaP) | pass (VABAR's GaP) | pass | pass | written, re-check pass |
| `robosimstudio_insert_plate_act` | dry run | dry run | dry run | dry run | |
| `robosimstudio_tape_in_drawer_act` | dry run | dry run | dry run | dry run | |
| `robotwin_5task_pi05` | programs validate statically | | not run (4x 80 GB) | released checkpoints, 250 held-out scenes ([reproduction.md](reproduction.md)) | |

The two RoboSimStudio settings were checked on the CPU only: every entry point as a dry run, their programs with
`tests/check_programs.py`, and scene resets of both task packages, which give the object poses recorded in the paper's
demonstrations (4 seeds each, within 0.1 mm) and the held-out scene files of 200 scenes each.

Smoke trainings use `scripts/train.py --final-only` (one checkpoint) and their outputs are deleted after the check.

Commands (from the repository root, in the benchmark's environment):

```bash
python scripts/collect.py --setting S --out work/smoke/S --n 2 --workers 1
python -m benchmarks.<bench>.collect TASK privileged_code/S/initial 2 work/smoke/S_initial/demo.hdf5 --seed-start 3000000 --workers 1
python scripts/train.py --setting S --data work/smoke/S --out work/smoke/S_run --steps 200
python scripts/eval.py --setting S --run work/smoke/S_run --checkpoint last --split dev --n 2 --workers 1 --out work/smoke/S_eval.json
python scripts/check_env.py --setting S
```

## Agent loop

| Check | Command | Host | Result |
|---|---|---|---|
| authoring workspace and agent command | `scripts/write_initial_code.py --setting S --out WS --dry-run` (every setting) | CPU | pass |
| one full improvement cycle, local job mode, stub agent | `scripts/improve.py --setting robomimic_square_bcrnn --gpus 0 --make-initial --initial-n 2 --initial-steps 200 --agent stub` | 1 GPU | pass: run folder, workspace and prompt built; local scheduler; code check 2/2, collect 2 demos, probe training, dev evaluation, failure analysis written |

## Setup scripts

| Script | Host | Result |
|---|---|---|
| `setup/robomimic.sh` | CPU, fresh environment | pass; `check_env.py --setting robomimic_square_bcrnn` in that environment: PASS 3/3 |
| `setup/mimicgen.sh` | 1 GPU, fresh environment, 2 min | pass; check_env *MimicGen Coffee*, *MimicGen Kitchen*, *MimicGen Three Piece Assembly*: each PASS 3/3, identical actions |
| `setup/aloha.sh` | 1 GPU, fresh environment, 1 min | pass; check_env PASS (3 kept of 7 attempts, as the reference) |
| `setup/maniskill.sh` | 1 GPU, fresh environment, 1 min | pass; check_env PASS 3/3, identical actions |
| `setup/libero.sh` | 1 GPU, fresh environment, 2 min | pass; check_env PASS (2 of 3 scenes solved), identical on re-check |
| `setup/robotwin.sh` | 1 GPU (L40S), fresh environment, 39 min (compiles pytorch3d and CuRobo); asset download 16 GB, 3 min | pass; check_env PASS, identical actions |
| `setup/openpi.sh` | CPU, fresh environment | pass; loads the released π0.5 checkpoint and predicts an action chunk; evaluation ran in an existing openpi environment |
| `setup/yamlab.sh` | 1 RTX-class GPU (L40S), fresh environment, about 85 min (Isaac Sim, Isaac Lab, assets) | pass; check_env PASS (same solved scenes as the reference; action hashes differ, reported as warnings) |
| `setup/vabar.sh` | 1 GPU (L40S), fresh environment | pass; smoke (collect, train, evaluate) and check_env PASS 3/3 |
| `setup/robosimstudio.sh` | 1 GPU (A100), fresh environment, 2 min | pass; smoke and check_env PASS 3/3, identical actions; privileged-code episode identical to the paper's environment |

Every fresh environment was built in empty `envs/`, `third_party/` and uv cache folders and deleted after its check.

## Profiles and privileged tools

Run on one host (8x V100 32 GB, one GPU, one simulator process at a time) in environments built with the setup
scripts above (`setup/{mimicgen,robomimic,libero,aloha,maniskill,robotwin}.sh`).

| Check | Command | Result |
|---|---|---|
| unit tests (profiles, registry views, the shared privileged tools on a mock scene and a mocked SimScale episode, the visibility report's accounting, a mock backend, the graph prompt and the authoring workspace under every profile) | `python -m pytest tests` | 57 passed |
| every released program loads and validates | `python tests/check_programs.py` | pass, 0 errors |
| prompt templates fill for all settings | `python agent/prompt/check_prompts.py` | 16/16 pass |
| released code (final and initial) on 3 fixed scenes, under their recorded profile and with `GAP_GRAPH_PROFILE=hybrid` | the `scripts/check_env.py` collection call | robomimic, MimicGen (3), LIBERO-Long, ALOHA, ManiSkill3: same scenes solved, same episode lengths, same actions under both profiles; RoboTwin 2.0: same scenes solved under both profiles |
| the shared privileged tools on a live scene of each backend: result fields, boxes containing the collision geometry, joint positions equal to the simulator's, start conditions, and `evaluate_condition({"success": {}})` = `get_success` = the native check when a released program ends | - | *MimicGen Three Piece Assembly*, *MimicGen Kitchen*, *MimicGen Coffee*, *robomimic Square*, *LIBERO-Long* task 3, *ALOHA sim Insertion*, *ManiSkill3 LiftPegUpright*, *RoboTwin 2.0 Move Can to Pot*: pass |
| each core privileged skill's canonical script on a live hybrid connector | | LIBERO-Long task 3: all eleven run; ALOHA, ManiSkill3: the skills the scene supports run; RoboTwin 2.0: the perception and verification skills run |
| visibility report on 2–4 recorded episodes per setting (demos, and a recorded evaluation or code check where noted): object masks over the policy's camera frames, pixels, share hidden, in-view rate | `agent/visibility/run.py` (`fx visibility`) | *robomimic Square* (demos, evaluation), *MimicGen Coffee*, *MimicGen Kitchen*, *MimicGen Three Piece Assembly*, *LIBERO-Long* (demos), *ALOHA sim Insertion* (demos, code check), *ManiSkill3 LiftPegUpright*, *VABAR Scissor Hanging*, *RoboSimStudio Insert Plate* (demos, evaluation), *RoboSimStudio Tape in Drawer* (demos), *SimScale Put Pot on Cooktop* (demos, evaluation; RTX-class GPU), *RoboTwin 2.0 Pick Dual Bottles* (demos, evaluation), *RoboTwin 2.0* five tasks (demos): masks line up with the frames |
| SimScale | | unit tests only (Isaac Sim needs an RTX-class GPU) |

