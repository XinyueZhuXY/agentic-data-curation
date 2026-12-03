#!/usr/bin/env bash
# Reproduce the final-code-data column of the paper's tables: for each setting, collect the final data from the
# final privileged code, train the policy with the fixed recipe, and evaluate it on the held-out evaluation scenes.
#
#   scripts/reproduce_table.sh                       # all single-task settings
#   scripts/reproduce_table.sh mimicgen_coffee_act   # selected settings
#
# Each benchmark needs its own environment (benchmarks/<bench>/README.md). WORK (default ./work) holds data, runs
# and results; finished steps are skipped when the script is run again.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
WORK=${WORK:-work}

SINGLE=(
  robomimic_square_bcrnn
  mimicgen_three_piece_assembly_bctransformer
  robotwin_pick_dual_bottles_dp
  mimicgen_kitchen_dp
  yamlab_put_pot_on_cooktop_dp
  aloha_insertion_act
  mimicgen_coffee_act
  vabar_scissor_hanging_act
  maniskill_lift_peg_upright_act
  robosimstudio_insert_plate_act
  robosimstudio_tape_in_drawer_act
)
SETTINGS=("$@")
[ ${#SETTINGS[@]} -eq 0 ] && SETTINGS=("${SINGLE[@]}")

mkdir -p "$WORK/results"
for s in "${SETTINGS[@]}"; do
  data="$WORK/data/$s" run="$WORK/runs/$s" out="$WORK/results/$s.json"
  echo "== $s"
  [ -e "$data/.done" ] || { python scripts/collect.py --setting "$s" --out "$data" && touch "$data/.done"; }
  [ -e "$run/.done" ] || { python scripts/train.py --setting "$s" --data "$data" --out "$run" && touch "$run/.done"; }
  [ -e "$out" ] || python scripts/eval.py --setting "$s" --run "$run" --split heldout --out "$out"
done

python - "$WORK/results" <<'PY'
import json, sys
from pathlib import Path
for f in sorted(Path(sys.argv[1]).glob("*.json")):
    r = json.loads(f.read_text())
    print(f"{f.stem:46s} {r['successes']:4d}/{r['n']:<4d} {100 * r['success']:5.1f}")
PY
