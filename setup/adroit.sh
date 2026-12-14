#!/usr/bin/env bash
# Adroit Door: gymnasium-robotics 1.4.2, mujoco 3.17.0, Python 3.10; the ACT model of LeRobot 0.4.4.
source "$(dirname "$0")/_common.sh"
mkvenv adroit 3.10
uv pip install -q torch==2.10.0 torchvision==0.25.0 einops gymnasium==1.4.0 gymnasium-robotics==1.4.2 mujoco==3.17.0 \
  numpy==1.26.4 scipy==1.15.3 h5py==3.16.0 imageio==2.38.0 imageio-ffmpeg opencv-python-headless==4.11.0.86 matplotlib \
  psutil tqdm termcolor
pin_checkout https://github.com/ARISE-Initiative/robomimic.git 9ce065180dbcc38ddf8fa4218daa2e75b5fdc28a "$SRC/robomimic_dexmimicgen"   # for the policy training
uv pip install -q --no-deps -e "$SRC/robomimic_dexmimicgen" lerobot==0.4.4
install_release
uv pip install -q numpy==1.26.4 scipy==1.15.3
echo "ready: $ENVS/adroit/bin/python   next: docs/new_tasks.md"
