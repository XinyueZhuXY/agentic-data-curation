#!/usr/bin/env bash
# pi0.5 policy environment for the RoboTwin 2.0 five-task setting: RoboTwin's policy/pi05 (its openpi fork, at the
# RoboTwin commit of setup/robotwin.sh) installed with `uv sync` into policy/pi05/.venv, patched once with
# policies/openpi/patch_openpi.py (training compatibility). Run setup/robotwin.sh first for the simulator
# environment (it also installs openpi-client, which the evaluation client needs). Evaluation serves one checkpoint
# on one GPU with at least 48 GB; full fine-tuning needs 4x 80 GB.
source "$(dirname "$0")/_common.sh"
pin_checkout https://github.com/RoboTwin-Platform/RoboTwin.git 13c3c47ff4312dd62484bcd51be034af55c062d1 "$SRC/RoboTwin"
cd "$SRC/RoboTwin/policy/pi05"
unset VIRTUAL_ENV
GIT_LFS_SKIP_SMUDGE=1 uv sync -q
.venv/bin/python "$REPO/policies/openpi/patch_openpi.py"
cd "$REPO"
echo "export OPENPI_ROOT=$SRC/RoboTwin/policy/pi05 OPENPI_PYTHON=$SRC/RoboTwin/policy/pi05/.venv/bin/python"
echo "ready: $SRC/RoboTwin/policy/pi05/.venv/bin/python   next: source $ENVS/robotwin.env && python scripts/eval.py" \
     "--setting robotwin_5task_pi05 --run downloads/robotwin_5task_pi05/final_code --split heldout --out pi05.json"
