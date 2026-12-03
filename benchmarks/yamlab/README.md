# SimScale adapter

PutPotOnCooktop-v0 (bimanual I2RT YAM, 14-D absolute joint targets at 30 Hz) with one fixed asset pair (Pot/pot_033 +
Cooktop/cooktop_033), SimScale's evaluation mode (pick held 8 frames, place held 30 frames, 5400-frame horizon), grasp
clamp on, no domain randomization; one integer seed = one scene from the task's own pose distribution (`yam_env.py`).
`collect.py` runs privileged code (a GaP program) through `sim_adapters/backends/yamlab/` (YAM kinematics, robot.* tools, cameras with
depth) and streams the policy's frames (top / left / right, 240x320) into a LeRobot v3 dataset next to `OUT.hdf5`.
`eval.py` runs 25 envs per Isaac process in lockstep waves; the LeRobot policy runs in `policy_server.py`.

Pinned versions: SimScale ec0455d (https://github.com/ARISE-Initiative/simscale), Isaac Sim 5.1.0, Isaac Lab f4aa17f8
(isaaclab 0.54.3); policy side LeRobot 0.4.4 in its own interpreter. Install SimScale and its Isaac Sim environment
from the official repo; assets: HF `yamlab/yamlab_datasets`, `tasks_data/PutPotOnCooktop`.

Environment: `YAMLAB_DATA` (the PutPotOnCooktop dataset folder; default `$DATA_ROOT/yamlab_datasets/tasks_data/
PutPotOnCooktop`), `OPEN_ROBOT_SKILLS` (optional skill registries),
`LEROBOT_PYTHON` (LeRobot 0.4.4 interpreter), `YAMLAB_PYTHON` (Isaac Sim interpreter for eval workers).

Scenes: held-out 160,900,000-160,900,199; development 160,400,000+; 160,000,000-160,299,999 reserved for privileged-code
development. Demonstration seeds are free outside these blocks.

```
export PYTHONPATH=$PWD LEROBOT_PYTHON=/path/to/lerobot/bin/python YAMLAB_PYTHON=$(which python)
# under SimScale's Isaac Sim interpreter; writes data/yamlab/demo.hdf5 and data/yamlab/lerobot
python -m benchmarks.yamlab.collect put_pot_on_cooktop privileged_code/yamlab_put_pot_on_cooktop_dp/final 100 \
    data/yamlab/demo.hdf5 --seed-start 58250000 --action-noise 0.01 --workers 4
$LEROBOT_PYTHON -m policies.train --policy dp --data data/yamlab/lerobot --out runs/yamlab_dp --steps 100000 --seed 105
python -m benchmarks.yamlab.eval --task put_pot_on_cooktop --arch dp --ckpt runs/yamlab_dp --split heldout --n 200 \
    --n-action-steps 12 --workers 2 --out results/yamlab_heldout.json
```
