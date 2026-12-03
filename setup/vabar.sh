#!/usr/bin/env bash
# VABAR Scissor Hanging (ACT): VABAR c421a21 on RoboSimStudio 39b7a6e (Newton, Warp 1.18) with its own GaP (06dd619)
# and open-robot-skills (b15859a) side by side, as the benchmark's release describes. Installed with `uv sync`;
# the cuRobo tool bundle is built against a CUDA 12.8 toolkit (installed with micromamba when nvcc 12.8 is not on
# PATH); the RTX renderer needs libOpenGL.so.0 (conda-forge libopengl when the system has none). Applies
# benchmarks/vabar/patches/. The policy trains and runs under LeRobot 0.4.4: the setup/mimicgen.sh environment
# (built when missing), or LEROBOT_PYTHON.
#
# Writes $ENVS/vabar/bin/python, a launcher for VABAR's interpreter with the variables below set (VABAR_ROOT,
# LEROBOT_PYTHON, CUDA_HOME, ...; also in $ENVS/vabar/env.sh). This repository goes on its PYTHONPATH rather
# than being installed into VABAR's environment, which keeps VABAR's own GaP. The perception tools download
# GroundingDINO and SAM 3 on first use; SAM 3 is a gated Hugging Face model, so log in (or set HF_TOKEN) first.
source "$(dirname "$0")/_common.sh"
VABAR_URL=${VABAR_URL:-https://github.com/BerkeleyAutomation/VABAR.git}
W=$SRC/vabar
mkdir -p "$W"
pin_checkout "$VABAR_URL" c421a21 "$W/VABAR"
pin_checkout https://github.com/KeplerC/open-robot-skills.git b15859a244658abc6060f3aa3b6827780746a5fe "$W/open-robot-skills"
pin_checkout https://github.com/KeplerC/graph-as-policy.git 06dd6193e13eab816123febef1369deda0849d91 "$W/graph-as-policy"
apply_patch "$W/VABAR" "$REPO/benchmarks/vabar/patches/no_ring_markers.patch"

micromamba_bin() {
  [ -x "$W/micromamba/bin/micromamba" ] || { mkdir -p "$W/micromamba"
    curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/2.0.5 | tar -xj -C "$W/micromamba" bin/micromamba; }
  echo "$W/micromamba/bin/micromamba"
}
# CUDA 12.8 toolkit for cuRobo's extensions (torch in the bundle is built for CUDA 12.8)
if [ -z "${CUDA_HOME:-}" ] || ! "$CUDA_HOME/bin/nvcc" --version 2>/dev/null | grep -q "release 12.8"; then
  CUDA_HOME=$W/cuda128
  [ -x "$CUDA_HOME/bin/nvcc" ] || MAMBA_ROOT_PREFIX=$W/micromamba "$(micromamba_bin)" create -y -q -p "$CUDA_HOME" \
    -c nvidia/label/cuda-12.8.1 -c conda-forge cuda-toolkit
fi
# libOpenGL.so.0 for the RTX renderer's USD plugin; only that library is put on LD_LIBRARY_PATH
GLLIB=""
if ! ldconfig -p | grep -q "libOpenGL.so.0 "; then
  [ -e "$W/gl/lib/libOpenGL.so.0" ] || MAMBA_ROOT_PREFIX=$W/micromamba "$(micromamba_bin)" create -y -q -p "$W/gl" \
    -c conda-forge libopengl
  mkdir -p "$W/gllib" && ln -sf "$W/gl/lib/libOpenGL.so.0" "$W/gllib/libOpenGL.so.0"
  GLLIB=$W/gllib
fi
rm -rf "$W/micromamba/pkgs"   # package cache of the two installs above

(cd "$W/VABAR" && uv sync)
# Warp 1.18 on PyPI is a CUDA 13 build, which needs an NVIDIA driver for CUDA 13 (580 or newer); with an older driver
# it sees no GPU, so those machines get Warp's CUDA 12 build of the same version
DRV_CUDA=$(nvidia-smi 2>/dev/null | grep -o "CUDA Version: [0-9]*" | grep -o "[0-9]*$" || true)
if [ -n "$DRV_CUDA" ] && [ "$DRV_CUDA" -lt 13 ]; then
  uv pip install --python "$W/VABAR/.venv/bin/python" --no-deps --reinstall \
    "https://github.com/NVIDIA/warp/releases/download/v1.18.0/warp_lang-1.18.0+cu12-py3-none-manylinux_2_28_x86_64.whl"
fi
# the tool bundles the released programs use (cuRobo, geometry, GroundingDINO, SAM 3), each in its own venv
(cd "$W/open-robot-skills/tools/curobo" && PATH=$CUDA_HOME/bin:$PATH CUDA_HOME=$CUDA_HOME uv sync)
for p in initial final; do
  (cd "$W/VABAR" && PATH=$CUDA_HOME/bin:$PATH CUDA_HOME=$CUDA_HOME .venv/bin/gap skills install \
    --workflow "$REPO/privileged_code/vabar_scissor_hanging_act/$p/workflow")
done

# the policy's interpreter
if [ -z "${LEROBOT_PYTHON:-}" ]; then
  [ -x "$ENVS/mimicgen/bin/python" ] || bash "$REPO/setup/mimicgen.sh"
  LEROBOT_PYTHON=$ENVS/mimicgen/bin/python
fi

mkdir -p "$ENVS/vabar/bin"
cat > "$ENVS/vabar/env.sh" <<EOF
# VABAR environment (written by setup/vabar.sh); source it, or use $ENVS/vabar/bin/python
export VABAR_ROOT=$W/VABAR VABAR_OPEN_ROBOT_SKILLS=$W/open-robot-skills LEROBOT_PYTHON=$LEROBOT_PYTHON
export CUDA_HOME=$CUDA_HOME PATH=$CUDA_HOME/bin:$(dirname "$(command -v uv)"):\$PATH
export GAP_TOOL_BUNDLE_LINGER=1 ROBOSIMSTUDIO_PLANNER_CACHE=1 GAP_TRACE_ASSETS=0
export PYTHONPATH=$REPO\${PYTHONPATH:+:\$PYTHONPATH}
EOF
# only when the system has no libOpenGL.so.0 (see above)
[ -z "$GLLIB" ] || echo "export LD_LIBRARY_PATH=$GLLIB\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}" >> "$ENVS/vabar/env.sh"
cat > "$ENVS/vabar/bin/python" <<EOF
#!/usr/bin/env bash
source "$ENVS/vabar/env.sh"
exec "$W/VABAR/.venv/bin/python" "\$@"
EOF
chmod +x "$ENVS/vabar/bin/python"
"$ENVS/vabar/bin/python" -c "import vabar, robosimstudio, gap; print('vabar', vabar.__file__)"
echo "policy interpreter (train.py, the policy server): $LEROBOT_PYTHON"
done_msg vabar vabar_scissor_hanging_act
