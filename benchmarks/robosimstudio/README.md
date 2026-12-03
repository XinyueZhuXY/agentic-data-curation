# RoboSimStudio adapter

Two tasks on a bimanual i2rt YAM cell, RoboSimStudio with MuJoCo physics on the CPU and 20 Hz control. The task ids
below are those of `collect.py` and `eval.py` (`common.TASKS`).

| Task | Setting | Task package | Policy images | Profile |
|---|---|---|---|---|
| `insert_plate` | `robosimstudio_insert_plate_act` | `twin_tasks/insert_plate_real` | 320x180, 320x200, 320x240 | hybrid |
| `tape_in_drawer` | `robosimstudio_tape_in_drawer_act` | `twin_tasks/tape_v3_real` | 320x180, 320x200, 320x240 | hybrid |

*RoboSimStudio Insert Plate* and *RoboSimStudio Tape in Drawer* are simulation digital twins of two real tasks (`twin_tasks/README.md`). The right
arm stands the cork plate in the dish rack, or puts the tape roll in the top drawer and closes it.

The policy acts every control step on the three cameras (`zed_left`, `left_wrist`, `right_wrist`, resized to the
task's policy image size) and the 14-D joint state, through the task's policy sensor model (per-episode encoder and
gripper offsets, per-step reading noise, per-camera frame lag; `common.py`), applied identically to the demonstrations
and at evaluation. Actions are 14-D absolute joint targets with gripper open fractions.

```
common.py       the tasks, cameras, policy inputs, policy sensor model, scene seed ranges
record.py       one collection worker: a GaP program on a list of seeds, recording the policy's frames, with noise and
                hand pushes (benchmarks/robosuite_common/perturb.py semantics on joint targets)
build_demos.py  recorded episodes -> robomimic-layout HDF5 (applies the policy sensor model)
collect.py      collection (rounds of seeds until N successes) and code checks (--check)
rollout.py      one evaluation worker: an ACT policy (benchmarks/vabar/policy_server.py) on a list of seeds
eval.py         evaluation over workers; held-out scene file export and check
frames.py       renders only the camera frames an open-loop ACT query can see
twin_tasks/     task root of Insert Plate and Tape in Drawer
```

The episodes are those of the GaP connection in `sim_adapters/backends/rss/` (RoboSimStudio's `GapEnvFacade`,
connector and IK; task files in `sim_adapters/tasks/robosimstudio/`). Under the hybrid profile the privileged code
reads the cameras and the read-only `sim.*` tools (`sim_adapters/backends/rss/privileged.py`).

Pinned versions: RoboSimStudio ba3650c (Newton 1.7.0, MuJoCo 3.15.0, Warp 1.18.0) from its own lock file, Python
3.12, GaP at the release's pinned commit. Physics runs on the CPU and cameras render with OpenGL through EGL. The
policy trains and runs under LeRobot 0.4.4 (`policies/act`, the `setup/mimicgen.sh` environment).
`setup/robosimstudio.sh` installs both.

Environment: `LEROBOT_PYTHON` (policy interpreter), `CUDA_VISIBLE_DEVICES` (one GPU for the policy and the EGL
renderer), `MUJOCO_EGL_DEVICE_ID` (default: that GPU), `ACT_N_ACTION_STEPS` (default 20), `POLICY_SENSORS` (default
1; 0 turns the sensor model off), `LAZY_RENDER` (default 1), `BUILD_WORKERS` (default 8).

| Task | Held-out evaluation seeds | Development seeds | Evaluation horizon |
|---|---|---|---|
| `insert_plate` | 249,000,000-249,000,199 | 249,100,000 + i | 3,000 steps (150 s) |
| `tape_in_drawer` | 245,000,000-245,000,199 | 245,100,000 + i | 3,000 steps (150 s) |

Demonstrations use seeds from 3,000,000 (`scripts/collect.py`); the evaluation ranges are refused.

```bash
export PYTHONPATH=$PWD LEROBOT_PYTHON=$PWD/envs/mimicgen/bin/python CUDA_VISIBLE_DEVICES=0   # release root
envs/robosimstudio/bin/python scripts/collect.py --setting robosimstudio_insert_plate_act --out work/data/plate
$LEROBOT_PYTHON scripts/train.py --setting robosimstudio_insert_plate_act --data work/data/plate --out work/runs/plate
envs/robosimstudio/bin/python scripts/eval.py --setting robosimstudio_insert_plate_act --run work/runs/plate \
    --split heldout --out plate_heldout.json
```

The checkpoint and the actions per chunk of each table column are in `scripts/settings.py`.
