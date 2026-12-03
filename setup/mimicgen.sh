#!/usr/bin/env bash
# MimicGen Coffee / Kitchen / Three Piece Assembly: mimicgen 1.0.0 (c0fbff2) with the robosuite commit MimicGen's
# installation guide names (b9d8d3de, version 1.4.1), robosuite-task-zoo 74eab7f (Kitchen), robomimic 0.3.1 (d0b37cf),
# mujoco 2.3.2, Python 3.10; LeRobot 0.4.4 (with its torch) for the ACT and Diffusion Policy settings.
source "$(dirname "$0")/_common.sh"
mkvenv mimicgen 3.10
uv pip install -q torch==2.5.1 "numpy<2.3" mujoco==2.3.2 h5py scipy
pin_checkout https://github.com/ARISE-Initiative/robosuite.git b9d8d3de5e3dfd1724f4a0e6555246c460407daa "$SRC/robosuite"
pin_checkout https://github.com/ARISE-Initiative/robosuite-task-zoo.git 74eab7f88214c21ca1ae8617c2b2f8d19718a9ed "$SRC/robosuite-task-zoo"
pin_checkout https://github.com/ARISE-Initiative/robomimic.git d0b37cf214bd24fb590d182edb6384333f67b661 "$SRC/robomimic"
apply_patch "$SRC/robomimic" "$REPO/benchmarks/robomimic/patches/robomimic_d0b37cf.patch"
pin_checkout https://github.com/NVlabs/mimicgen.git c0fbff2 "$SRC/mimicgen"
uv pip install -q -e "$SRC/robosuite" -e "$SRC/mimicgen"
uv pip install -q --no-deps -e "$SRC/robosuite-task-zoo"   # its install_requires pin outdated packages (MimicGen guide)
uv pip install -q --no-deps -e "$SRC/robomimic"
uv pip install -q "cmake<4" && uv pip install -q egl-probe   # robomimic's image rendering imports it; builds with CMake 3
uv pip install -q psutil tqdm termcolor tensorboard tensorboardX imageio imageio-ffmpeg matplotlib
uv pip install -q lerobot==0.4.4
install_release
done_msg mimicgen mimicgen_coffee_act
