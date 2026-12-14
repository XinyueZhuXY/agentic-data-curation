# robosuite_common

Shared code of the robomimic and MimicGen adapters. The DexMimicGen, Adroit and RoboCasa adapters use its collection,
perturbation, rendering and evaluation with their own `Env` and GaP connector
([`gap_common`](../gap_common), [`robocasa_common`](../robocasa_common)).

| file | role |
|---|---|
| `rsenv.py` | `Env`: the environment built from the dataset's `env_args`; `reset(seed)` seeds the scene |
| `graph_collect.py` | runs privileged code (a GaP program, `workflow/workflow.json`) and records successful demos; `main` is the command line of the adapters that collect from GaP programs only |
| `scripted_collect.py` | runs privileged code written as a plain Python program (`program.py` with `make_program(env)`); merges per-worker parts |
| `perturb.py` | noise injection (`--action-noise`) and state disturbances (`--perturb`, `--perturb-share`) |
| `program_utils.py` | controller helpers for scripted programs |
| `render_images.py` | renders camera images from stored simulator states (official-matching renderer) |
| `evaluate.py` | parallel rollouts of a checkpoint on the dev / held-out scenes |

Push spec: `STEP:hand|hand_left|hand_right|object:MM[:DIR[:STEPS]]`, DIR in `side|up|down|any`; when the program
first enters node STEP, the hand (or the object) is pushed MM mm. Hand pushes on robosuite's OSC_POSE delta control
are closed-loop on the measured hand along the push direction (the hand is displaced by MM, +-15%, at the push's last
step unless the program itself accelerates or brakes along that direction); an object push moves the step's object or, if the program names none, the free body nearest to the
hand. Recorded actions are always the program's own commands. Collects and checks always print `perturbed episodes
completed P/Q` (`episodes_line`). Checks take `--seeds A,B,..` (exactly those scenes) and `--record K --record-out FILE`
(failed episodes, up to 50, and the first K as `data/ep_<seed>`). Graph programs need the GaP runtime (`pip install -e .` at the repository root) and run through the backend of
`sim_adapters/` named by the program's `gap_program.json`.
