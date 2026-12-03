# MimicGen adapter

*MimicGen Coffee* D1, *MimicGen Kitchen* D1 and *MimicGen Three Piece Assembly* D1 (MimicGen core tasks, Panda, OSC_POSE delta actions at 20 Hz;
horizons 400 / 800 / 500). The environment is built from the official dataset's `env_args` (`tasks/<task>.env.json`).
Image observations (agentview + robot0_eye_in_hand) are always rendered from stored simulator states with the
renderer settings that reproduce the official frames (`vopt.geomgroup[0] = 0`, see `rsenv.py`), for training data
and for evaluation alike.

Pinned versions: mimicgen 1.0.0, robosuite 1.4.1, robomimic 0.3.1 (commit d0b37cf), mujoco 2.3.2, Python 3.10, torch 2.5.1, numpy
2.2.6; image policies are evaluated in the same simulator environment with LeRobot 0.4.4 added. Install from
https://github.com/NVlabs/mimicgen (with its pinned robosuite / robomimic). Benchmark data:
`hf://datasets/amandlek/mimicgen_datasets/core/<task>.hdf5`. Privileged code written under the vision profile runs through the backend of
`sim_adapters/` named by the program's `gap_program.json`; EGL rendering needs a visible GPU
(`MUJOCO_GL=egl`, `CUDA_VISIBLE_DEVICES`).

Scenes: held-out 2,000,000-2,000,199; development 1,000,000+; demonstrations 3,000,000+.

```
export PYTHONPATH=$PWD MUJOCO_GL=egl
# state data (BC-Transformer); --obs image --size 224 renders agentview + wrist images after collection
python -m benchmarks.mimicgen.collect coffee_d1 privileged_code/mimicgen_coffee_act/final 1000 data/demo.hdf5 \
    --seed-start 3000000 --action-noise 0.05 --obs image --size 224 --workers 16
python -m policies.train --policy act --data data/demo.hdf5 --out runs/coffee --steps 100000 --seed 101
python -m benchmarks.mimicgen.eval --task coffee_d1 --arch act --ckpt runs/coffee/train/model_epoch_500.pt \
    --n-action-steps 2 --device cuda --split heldout --n 200 --out results/coffee_heldout.json
```
Diffusion Policy data is converted with `policies/to_lerobot.py IN.hdf5 OUT_DIR --cameras
agentview_image,robot0_eye_in_hand_image --size 0`.
