# RoboCasa adapter

*RoboCasa Pick Counter to Sink* (`PnPCounterToSink` of RoboCasa v0.2 with the PandaOmron mobile manipulator) at 20 Hz with
700 steps. The kitchen is fixed (layout 1, style 1) and the object is an apple (`tasks/pnp_counter_to_sink.env.json`). The
12-number action layout is in `env.py`. The policy sees RoboCasa's three 128x128 cameras.

`gap_connector.py` is the GaP connector of this robot. It offers the arm, the gripper and the mobile base,
calibrated RGB-D cameras and the read-only `sim.*` tools. The tool table is in
`agent/prompt/reference/robocasa_pnp_counter_to_sink_act/privileged_code_graph.md`.

The robot drives its mobile base to the apple and back to the sink with the apple held. `env.py` measures how far the base
drives (`episode_info`), and code checks, collections and evaluations print how many episodes succeeded and drove. RoboCasa's
own success check is unchanged.

A start scene in which the object leaves the counter while the robot holds still is left out for every policy
(`scene_valid` in `benchmarks/robocasa_common/env.py`). Held-out evaluations, code checks and the rollouts of
`scripts/write_initial_code.py` run the next valid scene in its place; development evaluations, and runs on named seeds, go
without it. Evaluations and rollouts list the scenes left out as `excluded_seeds`, code checks in their summary line.

Pinned versions: robocasa 0.2 (756598a), robosuite 1.5.1, mujoco 3.2.6, Python 3.10, torch 2.10.0, numpy 1.23.5, LeRobot
0.4.4 in the same environment. Install with `setup/robocasa_kitchen.sh`, which downloads RoboCasa's assets. Run Python with
`PYTHONHASHSEED=0`, so that a seed gives the same scene in every process. A few seeds can give
another scene on another processor type.

Scenes: held-out from 2,000,000; development 1,000,000+; demonstrations 3,000,000+.

`privileged_code/robocasa_pnp_counter_to_sink_act/initial` is the code written in step 1 of [new_tasks.md](../../docs/new_tasks.md#run-the-agent).

```
export PYTHONPATH=$PWD MUJOCO_GL=egl PYTHONHASHSEED=0
python -m benchmarks.robocasa_kitchen.collect pnp_counter_to_sink privileged_code/robocasa_pnp_counter_to_sink_act/initial 1000 data/demo.hdf5 \
    --seed-start 3000000 --obs image --workers 4
python scripts/train.py --setting robocasa_pnp_counter_to_sink_act --data data/demo.hdf5 --out runs/pnp_counter_to_sink
python scripts/eval.py --setting robocasa_pnp_counter_to_sink_act --run runs/pnp_counter_to_sink --out results/pnp_counter_to_sink_heldout.json
```
