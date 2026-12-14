# RoboCasa GR-1 Tabletop adapter

*RoboCasa GR-1 Potato to Microwave* (`PnPPotatoToMicrowaveClose`, a GR-1 humanoid with two Fourier hands) at 20 Hz
with 720 steps. The environment is built from the released dataset's `env_args` (`tasks/potato_microwave.env.json`) and the
24-number action layout is in `env.py`. The policy sees the head camera `egoview` with the crop of the released dataset.

`gap_connector.py` is the GaP connector of this robot. It offers both hands' motion, named hand shapes (`skills.py`),
calibrated RGB-D cameras and the read-only `sim.*` tools. The tool table is in
`agent/prompt/reference/robocasa_potato_microwave_act/privileged_code_graph.md`.

A start scene in which the object leaves the counter while the robot holds still is left out for every policy
(`scene_valid` in `benchmarks/robocasa_common/env.py`). Held-out evaluations, code checks and the rollouts of
`scripts/write_initial_code.py` run the next valid scene in its place; development evaluations, and runs on named seeds, go
without it. Evaluations and rollouts list the scenes left out as `excluded_seeds`, code checks in their summary line.

Pinned versions: robocasa-gr1-tabletop-tasks 4840e67, robosuite a071383, mujoco 3.2.6, mink 0.0.5, Python 3.10, torch 2.10.0,
numpy 1.26.4, LeRobot 0.4.4 in the same environment. Install with `setup/robocasa.sh`, which downloads RoboCasa's assets. Run
Python with `PYTHONHASHSEED=0`, so that a seed gives the same scene in every process. A few seeds
can give another scene on another processor type.

Scenes: held-out from 2,000,000; development 1,000,000+; demonstrations 3,000,000+.

`privileged_code/robocasa_potato_microwave_act/initial` is the code written in step 1 of [new_tasks.md](../../docs/new_tasks.md#run-the-agent).

```
export PYTHONPATH=$PWD MUJOCO_GL=egl PYTHONHASHSEED=0
python -m benchmarks.robocasa.collect potato_microwave privileged_code/robocasa_potato_microwave_act/initial 1000 data/demo.hdf5 \
    --seed-start 3000000 --obs image --workers 4
python scripts/train.py --setting robocasa_potato_microwave_act --data data/demo.hdf5 --out runs/potato_microwave
python scripts/eval.py --setting robocasa_potato_microwave_act --run runs/potato_microwave --out results/potato_microwave_heldout.json
```
