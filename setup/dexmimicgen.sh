#!/usr/bin/env bash
# DexMimicGen Pouring and Drawer Cleanup: dexmimicgen 940e8a1, robosuite v1.5.1, robomimic 9ce0651 (its dexmimicgen branch),
# mujoco 3.2.6, Python 3.10; the ACT model of LeRobot 0.4.4.
source "$(dirname "$0")/_common.sh"
mkvenv dexmimicgen 3.10
uv pip install -q torch==2.10.0 torchvision==0.25.0 einops numpy==1.26.4 scipy==1.15.3 h5py==3.12.1 numba==0.60.0 \
  mujoco==3.2.6 mink==0.0.5 qpsolvers==4.13.0 quadprog==0.1.13 imageio==2.36.1 imageio-ffmpeg opencv-python-headless==4.11.0.86 \
  psutil tqdm termcolor matplotlib
pin_checkout https://github.com/ARISE-Initiative/robosuite.git 51cc01785bab80ffeed20da15e67d7dd4140e76a "$SRC/robosuite_v1.5.1"
pin_checkout https://github.com/ARISE-Initiative/robomimic.git 9ce065180dbcc38ddf8fa4218daa2e75b5fdc28a "$SRC/robomimic_dexmimicgen"
pin_checkout https://github.com/NVlabs/dexmimicgen.git 940e8a1b3ad70eb1925ada6b364b197de6bb2af9 "$SRC/dexmimicgen"
uv pip install -q "cmake<4" && uv pip install -q egl-probe   # robomimic's image rendering imports it; builds with CMake 3
uv pip install -q --no-deps -e "$SRC/robosuite_v1.5.1" -e "$SRC/robomimic_dexmimicgen" -e "$SRC/dexmimicgen" lerobot==0.4.4
install_release
uv pip install -q numpy==1.26.4 scipy==1.15.3
echo "ready: $ENVS/dexmimicgen/bin/python   next: docs/new_tasks.md"
