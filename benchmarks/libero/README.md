# LIBERO-10 (LIBERO-Long)

Adapter for the 10 tasks of the `libero_10` suite of [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO):
Franka Panda, 7-d OSC_POSE delta actions at 20 Hz, agentview + wrist RGB 256x256 (upright), 8-d state (eef pos,
axis-angle, gripper qpos), 10 settle steps, at most 520 steps.

`env.py` is the benchmark Env plus the hooks `robosuite_common/graph_collect.py` uses; `collect.py` runs privileged code
(GaP programs, one graph per task, `t0/`..`t9/`, N split by `libero10_counts.json`) into the official LIBERO HDF5 layout;
`eval.py` rolls out SmolVLA in-process; The GaP backend is `sim_adapters/backends/robosuite/libero.py`, the task specs `sim_adapters/tasks/libero/`.

Versions: [LeRobot](https://github.com/huggingface/lerobot) 0.4.4 with the `[libero]` extra (hf-libero 0.1.4,
robosuite 1.4.0, robomimic 0.2.0, bddl 1.0.1, mujoco 3.8.1), transformers 4.57.6, torch 2.10.0, Python 3.12;
SmolVLA from `lerobot/smolvla_base`. Env vars: `LIBERO_ROOT` (directory holding
`libero/libero`; default: the installed hf-libero), `LIBERO_CONFIG_PATH` (default `$DATA_ROOT/libero/config`), `DATA_ROOT`.

Scenes: dev = sampler seeds 1,000,000+ (task i % 10); held-out = 500 held-out generated scenes, sampler seeds
7,300,000 + 50 task + j (spares 7,301,000+); `--split official` = LIBERO's 500 official init states. Collects use
other seeds (the paper's runs: 195,000,000 + 50,000 per collect, + 5,000 per task).

```bash
# privileged-code demos: 1,500 attempts over the 10 tasks, successes kept (one 50,000-seed block per collect)
python -m benchmarks.libero.collect libero_10 privileged_code/libero_long_smolvla/final 1500 data/final/demo.hdf5 \
  --seed-start 195100000 --workers 6
# to LeRobot (what policies/lerobot trains on)
python policies/to_lerobot.py data/final/demo.hdf5 data/final/lerobot --cameras agentview_rgb,eye_in_hand_rgb \
  --rename agentview_rgb:image,eye_in_hand_rgb:image2 --state-keys ee_states,gripper_states --rot180 --size 0 \
  --like data/initial/lerobot --overwrite
# held-out evaluation: last checkpoint, 25 actions per chunk
python -m benchmarks.libero.eval --task libero_10 --arch smolvla --ckpt runs/smolvla_s14 --split heldout --n 500 \
  --workers 10 --n-action-steps 25 --out results/heldout.json
```
