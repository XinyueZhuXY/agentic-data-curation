# robomimic adapter

*robomimic Square* (NutAssemblySquare, proficient-human setting) with the robomimic BC-RNN policy on low-dim observations.
The environment is built from the official dataset's `env_args` (`tasks/square.env.json`); actions are OSC_POSE
deltas in [-1, 1] at 20 Hz; horizon 400.

Pinned versions: robosuite 1.5.1 (the official v1.5 datasets were recorded with it), mujoco 3.2.6, robomimic 0.3.1 (commit d0b37cf),
Python 3.10, torch 2.5.1, numpy 1.26.4. Install robomimic and robosuite from
https://github.com/ARISE-Initiative/robomimic and https://github.com/ARISE-Initiative/robosuite (robosuite 1.5.1
from PyPI with `--no-deps`). Benchmark data: `hf://datasets/robomimic/robomimic_datasets/v1.5/square/ph/low_dim_v15.hdf5`.
Running privileged code (GaP programs) additionally needs the GaP runtime (see `benchmarks/robosuite_common/README.md`).

Scenes: held-out 2,000,000-2,000,199; development 1,000,000+; demonstrations 3,000,000+.

```
export PYTHONPATH=$PWD
python -m benchmarks.robomimic.collect square privileged_code/robomimic_square_bcrnn/final 300 data/demo.hdf5 \
    --seed-start 3000000 --action-noise 0.1 --workers 16
python -m policies.train --policy bcrnn --data data/demo.hdf5 --out runs/square --steps 400000 --seed 1
python -m benchmarks.robomimic.eval --task square --arch bcrnn --ckpt runs/square/checkpoints/last.pth \
    --split heldout --n 200 --workers 24 --out results/square_heldout.json
```
Rollouts run on CPU.
