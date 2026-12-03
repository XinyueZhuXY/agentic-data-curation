#!/usr/bin/env bash
# Try a released policy in one command: install MimicGen (skipped when envs/mimicgen exists), download the
# final-code policy of MimicGen Coffee (ACT), evaluate it on held-out scenes, print its success rate and save a few
# rollout videos.
#
#   bash try.sh                 # 10 held-out scenes, 3 videos, on the least busy GPU
#   bash try.sh --n 50 --gpu 3  # more scenes, a chosen GPU
set -euo pipefail
N=10; GPU=""; VIDEOS=3; OUT=try_out
SETTING=mimicgen_coffee_act

usage() {
  cat <<EOF
Usage: bash try.sh [--n N] [--gpu ID] [--videos K] [--out DIR]

Installs MimicGen (setup/mimicgen.sh, skipped when envs/mimicgen exists), downloads the final-code policy of
MimicGen Coffee (scripts/download.py), evaluates it on N held-out scenes (scripts/eval.py), prints the success rate
and saves agentview videos of the first K episodes.

  --n N        held-out scenes to evaluate (default $N; the full held-out set is 200)
  --gpu ID     GPU to use (default: the GPU with the least memory in use)
  --videos K   rollout videos to save (default $VIDEOS)
  --out DIR    output folder (default $OUT): result.json and videos/seed<S>_{ok,fail}.mp4

Requirements: Linux, an NVIDIA GPU, git and uv (https://docs.astral.sh/uv/).
Other benchmarks and policies: docs/install.md and docs/reproduction.md.
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --n) N="$2"; shift 2 ;;
    --gpu) GPU="$2"; shift 2 ;;
    --videos) VIDEOS="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1 (see bash try.sh --help)"; exit 2 ;;
  esac
done

REPO="$(cd "$(dirname "$0")" && pwd)"
cd "$REPO"
PY="$REPO/envs/mimicgen/bin/python"
step() { printf '\n==> %s\n' "$*"; }

step "1/3  Install MimicGen"
if [ -x "$PY" ]; then
  echo "envs/mimicgen exists, skipping the installation"
else
  bash setup/mimicgen.sh
fi

step "2/3  Download the final-code policy of MimicGen Coffee"
RUN="downloads/$SETTING/final_code"
if [ -d "$RUN" ] && [ -n "$(ls -A "$RUN")" ]; then
  echo "$RUN exists, skipping the download"
else
  "$PY" scripts/download.py --setting "$SETTING" --column final_code --out downloads
fi

if [ -z "$GPU" ]; then
  GPU=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits 2>/dev/null \
        | sort -t, -k2 -n | head -1 | cut -d, -f1 | tr -d ' ')
  GPU=${GPU:-0}
fi

step "3/3  Evaluate on $N held-out scenes (GPU $GPU)"
mkdir -p "$OUT"
WORKERS=$(( N < 4 ? N : 4 ))
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU" MUJOCO_GL=egl "$PY" scripts/eval.py --setting "$SETTING" --run "$RUN" \
  --n "$N" --workers "$WORKERS" --video "$OUT/videos" --n-videos "$VIDEOS" --out "$OUT/result.json"

"$PY" - "$OUT" <<'EOF'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
r = json.loads((out / "result.json").read_text())
print(f"\nMimicGen Coffee, final-code policy: {r['successes']}/{r['n']} held-out scenes = {100 * r['success']:.1f}% success")
for v in sorted((out / "videos").glob("*.mp4")):
    print(f"  video: {v}")
EOF
echo
echo "Next: run Agentic Data Curation yourself with  bash examples/mimicgen_coffee/run.sh"
