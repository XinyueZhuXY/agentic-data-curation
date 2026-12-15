#!/usr/bin/env bash
# Start an improvement run on MimicGen Coffee from the initial privileged code in this folder.
#
#   bash examples/mimicgen_coffee/run.sh                # the full run on GPU 0
#   GPUS=0,1 bash examples/mimicgen_coffee/run.sh       # more GPUs
#   bash examples/mimicgen_coffee/run.sh --dry-run      # print every step, run nothing
#   bash examples/mimicgen_coffee/run.sh --agent stub   # one fixed cycle without a model, to check the installation
#   bash examples/mimicgen_coffee/run.sh --from-scratch # an agent writes the initial code first (scripts/adc.py run)
#
# Further options go to scripts/improve.py (--help lists them).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
PY="${PYTHON:-$REPO/envs/mimicgen/bin/python}"
[ -x "$PY" ] || PY="$(command -v python3)"     # before setup/mimicgen.sh has run: enough for --dry-run
cd "$REPO"
if [ "${1:-}" = "--from-scratch" ]; then
    shift
    exec "$PY" scripts/adc.py run --setting mimicgen_coffee_act --gpus "${GPUS:-0}" "$@"
fi
exec "$PY" scripts/improve.py --setting mimicgen_coffee_act --gpus "${GPUS:-0}" \
    --initial-program "$HERE/privileged_code" --make-initial "$@"
