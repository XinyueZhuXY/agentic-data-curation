#!/usr/bin/env bash
# RoboSimStudio Insert Plate and Tape in Drawer (ACT): RoboSimStudio ba3650c (Newton 1.7, MuJoCo 3.15 on the CPU, OpenGL renderer),
# Python 3.12, installed from RoboSimStudio's own lock file without the optional RTX renderer. The task packages
# (scenes, randomization, success checks, policy sensor models) ship in benchmarks/robosimstudio/twin_tasks.
# The policy trains and runs under LeRobot 0.4.4 in the setup/mimicgen.sh environment, built here when missing.
source "$(dirname "$0")/_common.sh"
pin_checkout https://github.com/robosimstudio/robosimstudio.git ba3650c4669fffabb7bd52802f4fdf6cdc66cb19 "$SRC/robosimstudio"
mkvenv robosimstudio 3.12
(cd "$SRC/robosimstudio" && UV_PROJECT_ENVIRONMENT="$ENVS/robosimstudio" uv sync -q --frozen --no-group rtx)
install_release   # GaP at the release's pinned commit
[ -x "$ENVS/mimicgen/bin/python" ] || bash "$REPO/setup/mimicgen.sh"
echo "export LEROBOT_PYTHON=$ENVS/mimicgen/bin/python"
done_msg robosimstudio robosimstudio_insert_plate_act
