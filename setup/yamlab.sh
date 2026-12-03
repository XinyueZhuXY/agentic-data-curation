#!/usr/bin/env bash
# SimScale Put Pot on Cooktop (Diffusion Policy): SimScale ec0455d on Isaac Sim 5.1.0 and Isaac Lab f4aa17f8, installed
# the way SimScale's install.sh does it (Python 3.11, torch 2.7.0+cu128, SimScale's LeRobot fork, isaacsim[all,extscache]
# from pypi.nvidia.com, Isaac Lab --install none), in a micromamba prefix (no root needed). Isaac Sim is NVIDIA
# software under its own license (OMNI_KIT_ACCEPT_EULA=YES accepts it). System libraries Isaac needs and many
# hosts lack (libOpenGL.so.0, libGLU.so.1, libhidapi) are unpacked from the Ubuntu packages into $ENVS/yamlab_syslibs.
# Assets: HF yamlab/yamlab_datasets, tasks_data/PutPotOnCooktop. The Diffusion Policy runs under LeRobot 0.4.4 in a
# second environment ($ENVS/lerobot). With ISAAC_PYTHON set to an existing Isaac Sim 5.1.0 interpreter, only SimScale
# and this repository are installed into it. Writes $ENVS/yamlab.env: source it before running anything SimScale.
# Needs an RTX-class GPU (Isaac Sim renders with RT cores) and about 30 GB of disk.
source "$(dirname "$0")/_common.sh"
export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PYTHONNOUSERSITE=1
pin_checkout https://github.com/ARISE-Initiative/simscale.git ec0455d "$SRC/yamlab"
LIBS=$ENVS/yamlab_syslibs
if [ ! -e "$LIBS/libGLU.so.1" ]; then
  mkdir -p "$LIBS/deb" && (cd "$LIBS/deb" && apt-get download libopengl0 libglu1-mesa libhidapi-hidraw0 libhidapi-libusb0)
  for d in "$LIBS"/deb/*.deb; do dpkg -x "$d" "$LIBS/x"; done
  cp -a "$LIBS"/x/usr/lib/x86_64-linux-gnu/*.so* "$LIBS/"
fi
if [ -z "${ISAAC_PYTHON:-}" ]; then
  P=$ENVS/yamlab
  export MAMBA_ROOT_PREFIX=$ENVS/.mamba
  MM=$ENVS/.mamba/bin/micromamba
  if [ ! -x "$MM" ]; then
    mkdir -p "$ENVS/.mamba"
    curl -sL https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj -C "$ENVS/.mamba" bin/micromamba
  fi
  [ -x "$P/bin/python" ] || "$MM" create -q -y -p "$P" -c conda-forge python=3.11 pip ffmpeg x264 \
    "libgcc-ng>=12.3" "libstdcxx-ng>=12.3" cmake make git-lfs
  unset VIRTUAL_ENV
  export PATH=$P/bin:$PATH CONDA_PREFIX=$P
  ISAAC_PYTHON=$P/bin/python
  PRELOAD="export LD_PRELOAD=$P/lib/libstdc++.so.6"   # conda's libicu needs a newer libstdc++ than older hosts have
  PIP="$ISAAC_PYTHON -m pip"
  $PIP install -q torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
  [ -d "$SRC/yamlab/deps/lerobot" ] || GIT_LFS_SKIP_SMUDGE=1 git clone -q https://github.com/RogerDAI1217/lerobot.git \
    "$SRC/yamlab/deps/lerobot"
  (cd "$SRC/yamlab/deps/lerobot" && git checkout -q 67031e9 && $PIP install -q -e .)
  $PIP install -q "isaacsim[all,extscache]==5.1.0" --extra-index-url https://pypi.nvidia.com
  [ -d "$SRC/yamlab/deps/IsaacLab" ] || git clone -q https://github.com/isaac-sim/IsaacLab.git "$SRC/yamlab/deps/IsaacLab"
  (cd "$SRC/yamlab/deps/IsaacLab" && git checkout -q f4aa17f87e2e5db5484f0b5974918573e8918ce2 &&
     echo Yes | TERM=xterm ./isaaclab.sh --install none)
  (cd "$SRC/yamlab/joylo" && $PIP install -q -e .)
  $PIP install -q coacd pymeshlab usd-core open3d portal
else
  PRELOAD=""
  PIP="$ISAAC_PYTHON -m pip"
fi
$PIP install -q -e "$SRC/yamlab" -e "$REPO"
$PIP install -q datasets==3.6.0 pandas==2.2.3 pyarrow==18.1.0   # the versions SimScale's LeRobot fork runs with (numpy 1.26)
"$ISAAC_PYTHON" - "$SRC/yamlab_datasets" <<'PY'   # retried: anonymous Hugging Face downloads are rate limited
import sys, time
from huggingface_hub import HfApi, snapshot_download
T = "tasks_data/PutPotOnCooktop/"
for part in (T + "objects/*", T + "*"):   # the scene assets first, then the benchmark's demonstrations
    for attempt in range(30):
        try:
            HfApi().dataset_info("yamlab/yamlab_datasets")   # raises when the hub refuses (snapshot_download would not)
            print(snapshot_download("yamlab/yamlab_datasets", repo_type="dataset", local_dir=sys.argv[1],
                                    allow_patterns=[part], max_workers=4))
            break
        except Exception as e:
            print(f"download of {part}, attempt {attempt + 1}: {str(e)[:200]}; retrying in 2 minutes", flush=True)
            time.sleep(120)
    else:
        sys.exit("could not download yamlab/yamlab_datasets; set HF_TOKEN or run this script again later")
PY
mkvenv lerobot 3.12 && uv pip install -q lerobot==0.4.4 && install_release
cat > "$ENVS/yamlab.env" <<EOF
export PATH=$(dirname "$ISAAC_PYTHON"):\$PATH OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PYTHONNOUSERSITE=1
export LD_LIBRARY_PATH=$LIBS:\${LD_LIBRARY_PATH:-}
$PRELOAD
export YAMLAB_PYTHON=$ISAAC_PYTHON LEROBOT_PYTHON=$ENVS/lerobot/bin/python
export YAMLAB_DATA=$SRC/yamlab_datasets/tasks_data/PutPotOnCooktop
EOF
echo "source $ENVS/yamlab.env"
echo "ready: $ISAAC_PYTHON   next: source $ENVS/yamlab.env && python scripts/check_env.py --setting yamlab_put_pot_on_cooktop_dp"
