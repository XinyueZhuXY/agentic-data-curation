#!/usr/bin/env bash
# robomimic Square (BC-RNN): robosuite 1.5.1, mujoco 3.2.6, robomimic 0.3.1 (commit d0b37cf), Python 3.10, torch 2.5.1.
source "$(dirname "$0")/_common.sh"
mkvenv robomimic 3.10
uv pip install -q torch==2.5.1 numpy==1.26.4 mujoco==3.2.6 h5py scipy
uv pip install -q --no-deps robosuite==1.5.1
uv pip install -q numba pillow opencv-python-headless pynput termcolor   # robosuite's own dependencies
pin_checkout https://github.com/ARISE-Initiative/robomimic.git d0b37cf214bd24fb590d182edb6384333f67b661 "$SRC/robomimic"
apply_patch "$SRC/robomimic" "$REPO/benchmarks/robomimic/patches/robomimic_d0b37cf.patch"
# without egl-probe (a GPU-selection helper that needs a CMake/EGL build; not used here)
uv pip install -q --no-deps -e "$SRC/robomimic"
uv pip install -q psutil tqdm termcolor tensorboard tensorboardX imageio imageio-ffmpeg matplotlib torchvision==0.20.1
install_release
done_msg robomimic robomimic_square_bcrnn
