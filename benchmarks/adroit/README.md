# Adroit adapter

*Adroit Door* (`AdroitHandDoor-v1` of Gymnasium-Robotics, the 24-joint ADROIT hand on a floating arm) at 100 Hz with 200
steps and absolute joint targets as actions. Success is the environment's own check, a door hinge angle of at least 1.35
rad. The policy sees two 224x224 scene cameras, `vil_camera` and `fixed`, and the 28 joint positions.

`gap_connector.py` is the GaP connector of this robot. It offers palm motion by inverse kinematics of the arm and wrist,
named hand shapes (`skills.py`), calibrated RGB-D cameras and the read-only `sim.*` tools. The tool table is in
`agent/prompt/reference/adroit_door_act/privileged_code_graph.md`. `perturb.py` gives noise injection and state
disturbances for joint-target actions.

Pinned versions: gymnasium-robotics 1.4.2, gymnasium 1.4.0, mujoco 3.17.0, Python 3.10, torch 2.10.0, numpy 1.26.4, LeRobot
0.4.4 in the same environment. Install with `setup/adroit.sh`.

Scenes: held-out 2,000,000-2,000,199; development 1,000,000+; demonstrations 3,000,000+.

`privileged_code/adroit_door_act/initial` is the code written in step 1 of [new_tasks.md](../../docs/new_tasks.md#run-the-agent).

```
export PYTHONPATH=$PWD MUJOCO_GL=egl
python -m benchmarks.adroit.collect door privileged_code/adroit_door_act/initial 1000 data/demo.hdf5 \
    --seed-start 3000000 --obs image --workers 4
python scripts/train.py --setting adroit_door_act --data data/demo.hdf5 --out runs/door
python scripts/eval.py --setting adroit_door_act --run runs/door --out results/door_heldout.json
```
