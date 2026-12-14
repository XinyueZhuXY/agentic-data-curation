# New tasks

Five tasks on humanoids, dexterous hands, bimanual dexterous manipulation and a mobile manipulator, for the same agent, prompt
template and tools as the paper's tasks. This repository contains their simulator back ends, GaP connectors, prompts and
run configurations.

| Task | Robot | Setting | Environment |
|---|---|---|---|
| *DexMimicGen Pouring* | GR-1 humanoid with two dexterous hands | `dexmimicgen_pouring_act` | `envs/dexmimicgen` |
| *DexMimicGen Drawer Cleanup* | two arms with dexterous hands | `dexmimicgen_drawer_cleanup_act` | `envs/dexmimicgen` |
| *Adroit Door* | dexterous hand | `adroit_door_act` | `envs/adroit` |
| *RoboCasa Pick Counter to Sink* | PandaOmron mobile manipulator | `robocasa_pnp_counter_to_sink_act` | `envs/robocasa_kitchen` |
| *RoboCasa GR-1 Potato to Microwave* | GR-1 humanoid with two dexterous hands | `robocasa_potato_microwave_act` | `envs/robocasa` |

Install the benchmark as in [install.md](install.md#3-set-up-your-benchmark). The policy is ACT with the official recipe
(100k steps, 20 actions per chunk). The agent's budget is 10,000 demonstrations, 4M training steps and 3 submissions on 200
held-out scenes, as for the paper's other single-task settings.

## Run the agent

```bash
PY=envs/adroit/bin/python S=adroit_door_act      # export PYTHONHASHSEED=0 for the two RoboCasa settings

# step 1, write the initial privileged code
$PY scripts/write_initial_code.py --setting $S --out work/initial
mkdir -p privileged_code/$S/initial && cp -r work/initial/workflow privileged_code/$S/initial/

# step 2, collect the initial data, train the initial policy and run the improvement agent
$PY scripts/improve.py --setting $S --gpus 0 --make-initial
```

Step 2 starts from `privileged_code/<setting>/initial`. `--initial-program DIR` names another folder. A `README.md` in it, with
what the code does and how often it succeeds, goes to the agent as the code's report. The agent's prompt then points to this
report and to the initial policy's development evaluation in place of the success numbers in `agent/prompt/generated/`.

The prompts are in [`agent/prompt/generated/`](../agent/prompt/generated), one file per setting.
[`agent/README.md`](../agent/README.md) describes the agent and its tools.

## Scenes

A scene is a seed. Held-out scenes start at 2,000,000, development scenes at 1,000,000 and demonstrations at 3,000,000.
The initial code's success in the prompts is measured on 500 scenes from 2,000,000, or on 500 valid scenes from 3,000,000 for
the two RoboCasa tasks.

- **Start scenes in RoboCasa.** A start scene in which the object leaves the counter while the robot holds still is left out
  for every policy (`scene_valid` in `benchmarks/robocasa_common/env.py`). Held-out evaluations, code checks and the rollouts
  in step 1 run the next valid scene in its place, development evaluations run without it.
- **Driving in *RoboCasa Pick Counter to Sink*.** The robot drives its mobile base to the apple and back to the sink with the
  apple held. An episode counts as driven when the base gets at least 0.25 m away from its start and covers at least 0.50 m.
  Code checks, collections and evaluations report how many episodes succeeded and drove, beside the simulator's own success
  check.
