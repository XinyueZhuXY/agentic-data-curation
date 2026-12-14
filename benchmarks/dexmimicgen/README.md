# DexMimicGen adapter

*DexMimicGen Pouring* (a GR-1 humanoid with two Fourier hands) and *DexMimicGen Drawer Cleanup* (two Panda arms with
Inspire hands), both at 20 Hz with horizons 400 / 550. The environment is built from the official dataset's `env_args`
(`tasks/<task>.env.json`) and the action layouts are in `env.py`. The policy sees three 224x224 cameras, `agentview` and
the two wrist cameras, rendered from stored simulator states for training data.

`gap_connector.py` is the GaP connector of these robots. It offers both hands' motion, named hand shapes (`skills.py`),
calibrated RGB-D cameras and the read-only `sim.*` tools. The tool tables are in
`agent/prompt/reference/<setting>/privileged_code_graph.md`.

Pinned versions: dexmimicgen 940e8a1, robosuite 1.5.1, robomimic 9ce0651, mujoco 3.2.6, mink 0.0.5, Python 3.10, torch
2.10.0, numpy 1.26.4, LeRobot 0.4.4 in the same environment. Install with `setup/dexmimicgen.sh`.

Scenes: held-out 2,000,000-2,000,199; development 1,000,000+; demonstrations 3,000,000+.

`privileged_code/dexmimicgen_pouring_act/initial` is the code written in step 1 of [new_tasks.md](../../docs/new_tasks.md#run-the-agent).

```
export PYTHONPATH=$PWD MUJOCO_GL=egl
python -m benchmarks.dexmimicgen.collect pouring privileged_code/dexmimicgen_pouring_act/initial 1000 data/demo.hdf5 \
    --seed-start 3000000 --obs image --workers 4
python scripts/train.py --setting dexmimicgen_pouring_act --data data/demo.hdf5 --out runs/pouring
python scripts/eval.py --setting dexmimicgen_pouring_act --run runs/pouring --out results/pouring_heldout.json
```
