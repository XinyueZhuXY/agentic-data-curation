#!/usr/bin/env bash
# RoboCasa Pick Counter to Sink: robocasa v0.2 (756598a), robosuite v1.5.1, mujoco 3.2.6, Python 3.10; the ACT model of LeRobot
# 0.4.4. Downloads the assets of the kitchen tasks (ROBOCASA_ASSETS=DIR keeps or reuses them in another folder).
source "$(dirname "$0")/_common.sh"
mkvenv robocasa_kitchen 3.10
uv pip install -q torch==2.10.0 torchvision==0.25.0 einops numpy==1.23.5 scipy==1.15.3 h5py==3.16.0 numba==0.56.4 \
  mujoco==3.2.6 imageio==2.38.0 imageio-ffmpeg opencv-python-headless==4.11.0.86 lxml pillow pyyaml psutil tqdm termcolor \
  matplotlib pygame pynput hidapi
pin_checkout https://github.com/ARISE-Initiative/robosuite.git 51cc01785bab80ffeed20da15e67d7dd4140e76a "$SRC/robosuite_v1.5.1"
pin_checkout https://github.com/robocasa/robocasa.git 756598a5be52e052339bb2d957426e39015c2afb "$SRC/robocasa"
pin_checkout https://github.com/ARISE-Initiative/robomimic.git 9ce065180dbcc38ddf8fa4218daa2e75b5fdc28a "$SRC/robomimic_dexmimicgen"   # for the policy training
robocasa_assets "$SRC/robocasa" textures fixtures generative_textures objaverse aigen_objs
uv pip install -q --no-deps -e "$SRC/robosuite_v1.5.1" -e "$SRC/robocasa" -e "$SRC/robomimic_dexmimicgen" lerobot==0.4.4
install_release
uv pip install -q --no-deps numpy==1.23.5 scipy==1.15.3   # robocasa v0.2 accepts numpy 1.23 only
echo "ready: $ENVS/robocasa_kitchen/bin/python   next: docs/new_tasks.md"
