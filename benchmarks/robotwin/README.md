# RoboTwin 2.0 adapter

Bimanual aloha-agilex tasks of [RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin) (`demo_clean` scenes).
`collect.py` runs privileged code (a GaP program) through the RoboTwin connector of `sim_adapters/`, with optional action noise and pushes,
and writes `demo.hdf5` plus the same episodes in RoboTwin's native layout. `prepare_native.py` (Diffusion Policy) and
`prepare_pi05.py` (pi0.5, with instructions) arrange those episodes the way the RoboTwin policy code reads them.
`eval.py` runs RoboTwin's own policy code under the `script/eval_policy.py` protocol. `multitask.py` and
`eval_pi05.py` handle the multi-task pi0.5 setting.

Pinned versions: RoboTwin `stable_2.0` @ `13c3c47ff4312dd62484bcd51be034af55c062d1` (assets: HF `TianxingChen/RoboTwin2.0`
@ `3dc3b798`; aloha-agilex, CuRobo `v0.7.8`), installed with its `script/_install.sh`; Python 3.10, torch 2.4.1+cu121,
sapien 3.0.0b1, mplib 0.2.1, numpy 1.26.4, scipy 1.10.1; DP extras zarr 2.12.0, hydra-core 1.2.0, diffusers 0.11.1.
pi0.5 uses RoboTwin's `policy/pi05` ([openpi](https://github.com/Physical-Intelligence/openpi) fork, `uv sync`), patched
once with `policies/openpi/patch_openpi.py`; the RoboTwin env also needs `openpi_client`.

Environment: `ROBOTWIN_ROOT` (RoboTwin checkout), `OPENPI_ROOT` (default `$ROBOTWIN_ROOT/policy/pi05`), `OPENPI_PYTHON`,
`GAP_PYTHON` (optional, used by `gap_program.json`: an interpreter with RoboTwin and GaP),
`DATA_ROOT`, and optionally `RT_TASKS` and `RT_RENDER_CAP`. Run everything from the release root with `PYTHONPATH=.`.

Seeds: held-out = the first 200 seeds from 2,000,000 that RoboTwin's own scripted solution solves (`splits/pick_dual_bottles_heldout.json`);
dev = the same from 1,000,000 (built on first use). Multi-task: held-out = `splits/<task>_heldout50.json` (50 per task from
9,000,000), dev = `<task>_dev50.json` (from 9,100,000). Code checks start at 4,000,000.
Authoring privileged code (`scripts/write_initial_code.py`, `sim_adapters/tasks/robotwin/`): development = `splits/<task>_gapdev.json` (200 scenes), held-out = `splits/<task>_gapfinal.json` (500 scenes), the seeds that RoboTwin's own scripted solution solves.

```bash
# Diffusion Policy, pick_dual_bottles
python -m benchmarks.robotwin.collect pick_dual_bottles privileged_code/robotwin_pick_dual_bottles_dp/final 100 \
    $DATA_ROOT/pdb/demo.hdf5 --seed-start 3000000 --workers 4
python -m benchmarks.robotwin.prepare_native $DATA_ROOT/pdb
python -m policies.train --policy dp_robotwin --data $DATA_ROOT/pdb/native --out runs/pdb_dp --steps 600 --seed 104 \
    --opt task=pick_dual_bottles --opt expect=100
python -m benchmarks.robotwin.eval --task pick_dual_bottles --arch dp --split heldout --n 200 --workers 2 \
    --ckpt runs/pdb_dp/dp/policy/DP/checkpoints/pick_dual_bottles-run-100-104/600.ckpt --out results/pdb_dp_heldout.json
# pi0.5, five tasks (PROGRAM_DIR/<task>/ per task)
python -m benchmarks.robotwin.collect multitask PROGRAM_DIR 250 $DATA_ROOT/rt5/demo.hdf5 --seed-start 3000000 --workers 2
python -m benchmarks.robotwin.prepare_pi05 $DATA_ROOT/rt5 --workers 2
python -m policies.train --policy pi05 --data $DATA_ROOT/rt5 --out runs/rt5_pi05 --steps 40000 --seed 101
python -m benchmarks.robotwin.eval --task multitask --arch pi05 --ckpt runs/rt5_pi05/ckpt/step_40000 --split heldout \
    --n 250 --out results/rt5_pi05_heldout/eval.json
```
