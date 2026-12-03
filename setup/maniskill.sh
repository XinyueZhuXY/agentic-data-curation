#!/usr/bin/env bash
# ManiSkill3 LiftPegUpright (ACT): mani-skill 3.0.0b15 (SAPIEN 3.0.0b1, CPU PhysX), Python 3.10; the ACT policy
# runs under LeRobot 0.4.4 (setup/mimicgen.sh environment, ACT_PYTHON).
source "$(dirname "$0")/_common.sh"
mkvenv maniskill 3.10
uv pip install -q mani-skill==3.0.0b15 sapien==3.0.0b1 numpy==1.26.4 torch==2.5.1 gymnasium==0.29.1 h5py scipy \
  setuptools==69.5.1   # sapien imports pkg_resources; torch 2.5.1 (CUDA 12.4 wheels) runs on drivers >= 550
install_release
[ -x "$ENVS/mimicgen/bin/python" ] || bash "$REPO/setup/mimicgen.sh"   # the policy's environment
echo "export ACT_PYTHON=$ENVS/mimicgen/bin/python"
done_msg maniskill maniskill_lift_peg_upright_act
