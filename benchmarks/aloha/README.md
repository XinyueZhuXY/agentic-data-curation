# ALOHA sim adapter (original ACT)

Bimanual *ALOHA Insertion* (`sim_insertion_human`) in the ACT repository's own `sim_env.py` (dm_control, joint-position
control at 50 Hz, 500 steps; success = maximum reward 4), with the original ACT implementation and recipe.

- `collect.py`: runs privileged code (a GaP program) through the ALOHA backend of `sim_adapters/` (task
  `sim_adapters/tasks/aloha/act_insertion.json`) and records commands, executed actions and simulator states (no images).
- `render_demos.py`: replays each demo in the benchmark env (bit-identical states required, reward 4 reached) and
  writes ACT-format episodes (`episode_<i>.hdf5` with the top camera images the policy sees).
- `eval.py`: the repo's `eval_bc` loop (temporal ensembling by default; `--n-action-steps K` executes K actions per
  chunk instead); scene i = `np.random.seed(seed_i)` + `sample_insertion_pose()`.

Pinned versions: tonyzhaozh/act @742c753c0d4a5d87076c8f69e5628c79a8cc5488 (unmodified; `pip install -e act/detr`),
mujoco 2.3.7, dm_control 1.0.14, Python 3.10, torch 2.5.1, torchvision 0.20.1, numpy 1.26.4, h5py, opencv, einops.
Install from https://github.com/tonyzhaozh/act. Env vars: `ALOHA_ACT_ROOT` (the ACT checkout).

Scenes: held-out 2,000,000-2,000,199; development 1,000,000+; demonstrations 3,000,000+.

```
export PYTHONPATH=$PWD MUJOCO_GL=egl
python -m benchmarks.aloha.collect insertion privileged_code/aloha_insertion_act/final 507 data/demo.hdf5 \
    --seed-start 3000000 --workers 8
python -m benchmarks.aloha.render_demos data/demo.hdf5 data/act
python -m policies.train --policy act_official --data data/act --out runs/insertion --steps 600 --seed 101
python -m benchmarks.aloha.eval --ckpt runs/insertion/policy_last.ckpt --split heldout --n 200 --out results/insertion.json
```
