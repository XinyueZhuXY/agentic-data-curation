# ManiSkill3 (LiftPegUpright)

Adapter for `LiftPegUpright-v1` of [ManiSkill3](https://github.com/haosulab/ManiSkill): Panda, normalized
`pd_ee_delta_pose` actions, CPU PhysX, horizon 100, policy observations base_camera RGB 128x128 + state
qpos|qvel|tcp_pose (25-D).

`collect.py` runs privileged code (a GaP program; vision profile, or the one `$GAP_GRAPH_PROFILE` names; base_camera 512x512 RGB-D) and re-renders the policy
frames from the recorded states (`render_states.py`, `ms3_to_demo.py`); its `demo.hdf5` is what `policies/act` trains
on (no conversion step). `eval.py` rolls out ACT (`act_server.py`). The GaP backend is
`sim_adapters/backends/maniskill/` (with `robosuite_shim/`), the task spec `sim_adapters/tasks/maniskill/`.

Versions: mani_skill 3.0.0b15, sapien 3.0.0b1, gymnasium 0.29.1, numpy 1.26.4, Python 3.10 (pip install
`mani-skill==3.0.0b15`, see the ManiSkill docs). Env vars: `GAP_SKILL_REGISTRIES` (skill registries for the
graph's perception tools, `:`-separated), `ACT_PYTHON` (interpreter for ACT training and evaluation, the `setup/mimicgen.sh`
environment with LeRobot 0.4.4 and robomimic), `DATA_ROOT`.

Scenes: dev seeds 1,000,000+; held-out seeds 185,900,000-185,900,199 (200 scenes); 185,000,000-185,999,999 is reserved
(privileged-code authoring and held-out evaluation), so collects use other seeds (the paper's runs: 57,000,000 + 50,000 per collect).

```bash
# benchmark data: the first 1,000 of ManiSkill's 1,015 released LiftPegUpright demos (RL, GPU sim), re-rendered
python -m mani_skill.utils.download_demo LiftPegUpright-v1 -o $DATA_ROOT/maniskill/demos
python -I benchmarks/maniskill/render_states.py \
  $DATA_ROOT/maniskill/demos/LiftPegUpright-v1/rl/trajectory.none.pd_ee_delta_pose.physx_cuda.h5 rendered.h5 --num-procs 16
python -m benchmarks.maniskill.ms3_to_demo rendered.h5 $DATA_ROOT/maniskill/official/demo.hdf5 --max-demos 1000
# privileged-code demos (1,000 kept, object pushes in half of the episodes)
python -m benchmarks.maniskill.collect lift_peg_upright privileged_code/maniskill_lift_peg_upright_act/final 1000 \
  data/final/demo.hdf5 --seed-start 57250000 --workers 6 --perturb rotate_align:object:25:side --perturb-share 0.5
# held-out evaluation: checkpoint of step 80,000, 20 actions per chunk (recipe default)
python -m benchmarks.maniskill.eval --task lift_peg_upright --arch act --ckpt runs/act_s101 --step 80000 \
  --split heldout --n 200 --workers 8 --out results/heldout.json
```
