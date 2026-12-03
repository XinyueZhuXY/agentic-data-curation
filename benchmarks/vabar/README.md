# VABAR adapter

`tool_hanging/scissors_level1` (YAM bimanual, RoboSimStudio on Newton, 60 Hz control): hang the scissors on the hook.
The policy acts at 10 Hz (one decision every 6 control steps, joint targets interpolated in between) on the two wrist
cameras (`eye_in_hand_left`, `eye_in_hand_right`, 180x320 RGB from a dedicated RTX renderer, `vabar_common.py`) and
the 14-D joint state. `collect.py` runs privileged code (a GaP program) in VABAR's fleet waves with the state recorder, renders
the policy's frames offline from the recorded states (`render_offline.py`) and writes a robomimic-layout HDF5
(`build_demos.py`) that the ACT trainer reads directly. `eval.py` runs `policy.py` (policy served by
`policy_server.py`); success = VABAR's goal held for 120 control steps with the scissors released, 3000-step limit.

Pinned versions: VABAR c421a21 on RoboSimStudio 39b7a6e (Newton, Warp 1.18), its own GaP 06dd619, open-robot-skills
b15859a, cuRobo built against CUDA 12.8. `bash setup/vabar.sh` installs this stack (VABAR's `uv sync`, the tool
bundles the programs use, a CUDA 12.8 toolkit and `libOpenGL.so.0` when the machine has none, and Warp's CUDA 12
build when the NVIDIA driver is older than 580) and writes
`envs/vabar/bin/python`, VABAR's interpreter with the variables below set and this repository on `PYTHONPATH`. The
perception tools download GroundingDINO and SAM 3 on first use (SAM 3 is gated on Hugging Face: log in first). The
policy trains and runs under LeRobot 0.4.4 (`policies/act`, the `setup/mimicgen.sh` environment).

Environment (set by `envs/vabar/env.sh`): `VABAR_ROOT` (VABAR checkout), `LEROBOT_PYTHON` (policy interpreter),
`VABAR_OPEN_ROBOT_SKILLS`, `GAP_TOOL_BUNDLE_LINGER=1 ROBOSIMSTUDIO_PLANNER_CACHE=1 GAP_TRACE_ASSETS=0`. Optional:
`POLICY_CAMERAS` (default `eye_in_hand_left,eye_in_hand_right`), `COLLECT_MAX_STEPS` (default 8500),
`EVAL_MAX_STEPS` (3000), `STOP_AFTER_SUCCESS_STEPS` (120), `REQUIRE_RELEASE` (1).

Scenes: held-out evaluation (`--split heldout`) = the frozen manifest's 25 scissors instances (episodes 2, 6, ..., 98)
+ episodes 100,000-100,174; development 3,000,000+.

```
bash setup/vabar.sh
V=envs/vabar/bin/python P=envs/mimicgen/bin/python
$V scripts/check_env.py --setting vabar_scissor_hanging_act
$V scripts/collect.py --setting vabar_scissor_hanging_act --out work/data/vabar      # 400 + 600 demos, final code
$P scripts/train.py --setting vabar_scissor_hanging_act --data work/data/vabar --out work/runs/vabar
$V scripts/eval.py --setting vabar_scissor_hanging_act --run work/runs/vabar --split heldout --workers 4 \
    --out work/results/vabar_heldout.json
```
