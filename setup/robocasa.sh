#!/usr/bin/env bash
# RoboCasa GR-1 Potato to Microwave: robocasa-gr1-tabletop-tasks 4840e67 with the robosuite commit a071383 (version
# 1.5.1) it runs on, mujoco 3.2.6, Python 3.10; the ACT model of LeRobot 0.4.4. Downloads RoboCasa's assets (13 GB;
# ROBOCASA_ASSETS=DIR keeps or reuses them in another folder).
source "$(dirname "$0")/_common.sh"
mkvenv robocasa 3.10
uv pip install -q torch==2.10.0 torchvision==0.25.0 einops numpy==1.26.4 scipy==1.15.3 h5py==3.16.0 numba==0.61.2 \
  mujoco==3.2.6 mink==0.0.5 qpsolvers==4.13.0 quadprog==0.1.13 gymnasium==1.4.0 imageio==2.38.0 imageio-ffmpeg \
  opencv-python-headless==4.11.0.86 lxml pillow pyyaml psutil tqdm termcolor matplotlib pynput
pin_checkout https://github.com/ARISE-Initiative/robosuite.git a071383d53568ab798eb315c0e95357911be922d "$SRC/robosuite_a071383"
pin_checkout https://github.com/robocasa/robocasa-gr1-tabletop-tasks.git 4840e671596f93ca03651524b9f72ffb1aadfeff "$SRC/robocasa_gr1"
pin_checkout https://github.com/ARISE-Initiative/robomimic.git 9ce065180dbcc38ddf8fa4218daa2e75b5fdc28a "$SRC/robomimic_dexmimicgen"   # for the policy training
robocasa_assets "$SRC/robocasa_gr1" textures fixtures generative_textures objaverse aigen_objs sketchfab lightwheel
uv pip install -q --no-deps -e "$SRC/robosuite_a071383" -e "$SRC/robocasa_gr1" -e "$SRC/robomimic_dexmimicgen" lerobot==0.4.4
install_release
uv pip install -q numpy==1.26.4 scipy==1.15.3
echo "ready: $ENVS/robocasa/bin/python   next: docs/new_tasks.md"
