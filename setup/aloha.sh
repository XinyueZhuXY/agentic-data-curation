#!/usr/bin/env bash
# ALOHA sim Insertion (official ACT): tonyzhaozh/act @ 742c753, mujoco 2.3.7, dm_control 1.0.14, Python 3.10,
# torch 2.5.1. Exports ALOHA_ACT_ROOT for the adapters.
source "$(dirname "$0")/_common.sh"
mkvenv aloha 3.10
pin_checkout https://github.com/tonyzhaozh/act.git 742c753c0d4a5d87076c8f69e5628c79a8cc5488 "$SRC/act"
uv pip install -q torch==2.5.1 torchvision==0.20.1 numpy==1.26.4 mujoco==2.3.7 dm_control==1.0.14 \
  einops opencv-python-headless h5py pyquaternion pyyaml rospkg ipython matplotlib
uv pip install -q -e "$SRC/act/detr"
install_release
echo "export ALOHA_ACT_ROOT=$SRC/act"
done_msg aloha aloha_insertion_act
