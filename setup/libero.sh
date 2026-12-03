#!/usr/bin/env bash
# LIBERO-Long (SmolVLA). Collection: LIBERO on robosuite 1.4.0 / mujoco 3.8.1 (Python 3.10), the simulator versions of
# hf-libero 0.1.4 that the paper's collections and evaluations ran on. Policy: LeRobot 0.4.4 with hf-libero 0.1.4
# (Python 3.12), in a second environment.
source "$(dirname "$0")/_common.sh"
mkvenv libero 3.10
pin_checkout https://github.com/Lifelong-Robot-Learning/LIBERO.git 8f1084e3132a39270c3a13ebe37270a43ece2a01 "$SRC/LIBERO"
uv pip install -q torch==2.5.1 mujoco==3.8.1 robosuite==1.4.0 bddl==1.0.1 termcolor easydict einops h5py scipy "numpy<2.3" \
  gym==0.25.2 future cloudpickle   # the parts of LIBERO's requirements.txt its environments import
uv pip install -q -e "$SRC/LIBERO"
# LIBERO's top-level libero/ is a namespace package that its setup.py does not install: put the checkout on the path
echo "$SRC/LIBERO" > "$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')/libero_checkout.pth"
install_release
mkvenv lerobot_libero 3.12
uv pip install -q "cmake<4"   # hf-libero -> robomimic 0.2.0 -> egl-probe, built with CMake 3
uv pip install -q "lerobot[smolvla]==0.4.4" hf-libero==0.1.4
install_release
echo "export LIBERO_ROOT=$SRC/LIBERO LEROBOT_PYTHON=$ENVS/lerobot_libero/bin/python"
done_msg libero libero_long_smolvla
