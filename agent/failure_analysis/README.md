# Subtask-aligned failure analysis

`run` turns recorded policy rollouts and the privileged-code demonstrations the policy was trained on into
`FAILURE_ANALYSIS.md`: measured facts about where failed rollouts first depart from the privileged code, what the hand and
the objects look like at the moments that decide success, and the likely data flaws: behaviors of the privileged code
that policies may find hard to learn. It never names a cause or a repair. It runs on CPUs (no GPU, no budget), a few minutes for ~200 rollouts.

In an agent workspace this folder is `tools/failure_analysis/` (the setting's `tasks/<setting>/*` files copied in beside
`run`), and the agent starts it with `tools/fx failure-analysis`, which fetches the
evaluation and the demos first. By hand, from the workspace root:

```
tools/fx eval E RUN STEP --n 200                     # every eval keeps its runs' low-dim record (failures and successes are both needed)
tools/fx fetch eval E                                # -> results/evals/E/rollouts/
tools/fx fetch data D                                # the demos RUN was trained on -> results/data/D/demo.hdf5
tools/failure_analysis/run NAME --data D --eval E [--eval E2 ...]
```

Each `--eval` is one group of rollouts (say, one checkpoint), shown side by side. Output:
`results/failure_analysis/NAME/FAILURE_ANALYSIS.md`. With fewer than ~20 failed rollouts most tests stay silent.

## What FAILURE_ANALYSIS.md contains

1. **Scores**: each group's evaluation success and how many of its recorded rollouts were analysed.
2. **Failure starts**: every rollout is split into the privileged code's nodes (subtasks) by matching its states to
   the demonstrations. A failed rollout is counted once, at the node where it first departs from the
   demonstrations in a way that is rarer in successful rollouts (timing, path, state, contact, or a robot contact
   the privileged code rarely makes).
3. **Failure endings**: the last state of each failed rollout.
4. **Precise moments**: in the top failure-start nodes, at each grasp, release or first touch the privileged code
   performs there, the quantities that best separate failed from successful rollouts, binned by distance beyond the
   demonstrated range (the demonstrations' own range), with the failure rate per bin (*tolerance seen*), how far the policy
   runs spread (*policy spread*), and the approach profile.
5. **Likely data flaws**: hesitations of the code (the hand nearly still for >= 5 steps while nothing acts), the code's
   modes (demonstrations that end a node in two different ways, e.g. two grasp angles), robot contacts and large wrist
   turns, each with the failure rate of rollouts that do the same.
6. **Files and data**.

## Files of a run (`results/failure_analysis/NAME/`)

| file | what |
|---|---|
| `FAILURE_ANALYSIS.md` | the report |
| `node_view/runs.csv` | one row per recorded rollout: group, episode, success, failure-start node, last state, every moment quantity |
| `node_view/attr.json` | per rollout: every deviation found (node, check, frame, detail) and the chosen origin |
| `node_view/facts.json`, `risks.json`, `steps.json` | precise moments and code modes; the other likely data flaws (hesitations, robot contacts, large wrist turns); code steps |
| `node_view/node_view.json` | the privileged code's node order and how well rollout frames are matched to nodes (`alignment_accuracy`) |
| `demo_tracks/` (the demonstrations), `rollouts/<group>/` | per-step tracks of every analysed demonstration and rollout |
| `logs/`, `node_view/*.log` | one log per step |

## How it works (one module per step)

| step | module | does |
|---|---|---|
| tracks | `tracks.py` + `scene.py` | replays every recorded state in the task's scene and records object poses, contacts, held/supported flags, gripper opening and arm joints |
| node view | `node_view.py`, `nodes.py` | labels demonstration frames with the running node; aligns every rollout frame to the privileged code's node order |
| attribution | `attribute.py` with `progress.py`, `reference.py`, `deviations.py`, `interaction.py`, `robot_contact.py`, `origin.py`, `grounding.py` | per-node norms from the demonstrations (duration, path, kNN state support, contact moments, robot contacts); each failed rollout's earliest deviation that is not common in successful ones |
| code steps | `steps.py` | cuts demonstrations into steps (node > state) and matches each failure to one |
| likely data flaws | `risks.py` | hesitations of the code, robot contacts, large wrist turns, with failure rates |
| facts | `facts.py`, `events.py` | precise moments, code modes (the fourth likely data flaw), `runs.csv` |
| report | `write.py` | `FAILURE_ANALYSIS.md` |

Thresholds live at the top of each module and in `config.py`. Demonstrations without `step_index` (e.g. human
demonstrations) are split at gripper close/open events (`gripper_phases.py`).

## Task files (`tasks/<setting>/`)

- `task.json`: the objects (`semantic_entities`: which bodies/geoms each is, its role, articulated joints), the
  quantities compared in every node (`ood_localization`), followed object, surfaces, joints and goal (`describe`;
  `opening_unit` is the unit of the gripper opening, mm by default and % for a dexterous hand), and the data
  conventions printed in section 6. Optional `states_from` (e.g. `["obs/state", "states"]`): the
  recorded simulator state of a frame is these datasets side by side (`run` writes views of the demos and rollouts
  with that `states` under `inputs/` first; the RoboSimStudio twins record the robot and the objects apart).
- `scene.py`: how to rebuild a recorded episode's scene, write a recorded state into it, and which geoms are the
  fingers and the robot (see `scene_base.py`). MuJoCo scenes rebuild from the episode's `model_file`
  (`recorded_scene.py` is their base class for the robots of DexMimicGen, Adroit and RoboCasa); RoboTwin,
  SimScale, VABAR and ManiSkill scenes go through the benchmark adapter in `benchmarks/<bench>/`. The RoboSimStudio twin scenes
  (`rss_*`) load the twin's own native MuJoCo model of each episode seed (`core/randomize.py` of the twin under
  `$FTD_SL`); the twins themselves are not part of this repository.

Environment variables read by the scenes: `ROBOSUITE_ASSETS`, `MIMICGEN_ASSETS`, `LIBERO_ASSETS` (default: the
installed packages), `ALOHA_ASSETS` (the ACT repository's `assets/`), `YAMLAB_DATA`, `ROBOTWIN_ADAPTER`,
`YAMLAB_ADAPTER` (default: `benchmarks/<bench>/` of this repository), `VABAR_TASK`, `FTD_SL` (the tree holding the
RoboSimStudio twins), `FAILURE_ANALYSIS_CUDA`.
The multi-task settings run one analysis per task through `agent/controller/failure_analysis_by_task.py`
(`robotwin_5task_pi05` keeps one `tasks/<task>.json` per task).

## Changing it

To change the analysis, copy the folder, edit the copy, and run the copy (`analysis/failure_analysis_mine/run NAME ...`).
The copy imports only its own modules. Each step also runs on its own, e.g.
`PYTHONPATH=analysis python -m failure_analysis_mine.facts --view results/failure_analysis/NAME/node_view --out f.json`.
