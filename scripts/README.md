# Scripts

Uniform entry points over the benchmark adapters (`benchmarks/`) and the policy trainers (`policies/`). Every
setting id is defined in `settings.py`: benchmark, task, policy, recipe options and the choices of the
final run (data collections, training length and seed, evaluated checkpoint, actions per chunk). Run from the
repository root with the benchmark's environment active (see `benchmarks/<bench>/README.md`).

```
export PYTHONPATH=$PWD
# data: the final collections from the final privileged code, mixed, then converted for the policy
python scripts/collect.py --setting mimicgen_coffee_act --out data/coffee
# or one collection with your own settings (initial code, noise injection / state disturbances)
python scripts/collect.py --setting mimicgen_coffee_act --out data/coffee_init \
    --program privileged_code/mimicgen_coffee_act/initial --n 1000 --noise 0.05
# train with the fixed recipe (length and seed of the final run unless given)
python scripts/train.py --setting mimicgen_coffee_act --data data/coffee --out runs/coffee
# evaluate the final run's checkpoint on the 200 held-out scenes
python scripts/eval.py --setting mimicgen_coffee_act --run runs/coffee --split heldout --out results/coffee.json
```

| script | options |
|---|---|
| `collect.py` | `--setting`, `--out`, `--program DIR`, `--n`, `--noise SIGMA`, `--push SPEC` (repeatable), `--push-share P`, `--seed-start S`, `--workers K`, `--dry-run` |
| `train.py` | `--setting`, `--data DIR`, `--out RUN`, `--steps N`, `--seed K`, `--opt key=value`, `--final-only`, `--dry-run` |
| `eval.py` | `--setting`, `--run RUN`, `--column COLUMN`, `--scenes FILE\|none`, `--checkpoint last\|STEP`, `--split dev\|heldout`, `--n`, `--start`, `--actions-per-chunk K`, `--workers W`, `--out`, `--dry-run` |
| `download.py` | `--setting`, `--what checkpoints\|demos`, `--column`, `--with-images`, `--out`: fetch released files |
| `reproduce_table.sh` | `[SETTING ...]`: collect, train and evaluate each setting on its held-out scenes (default: the eleven single-task settings) |
| `mix.py` | `OUT.hdf5 PATH[:N] ...`: one data set linking the first N demos of each input |
| `write_initial_code.py` | `--setting`, `--out WS`, `--task-index K`, `--profile hybrid\|vision\|privileged`, `--prompt clean\|legacy` (`legacy`: the prompt the released initial privileged code was written with), `--briefing-seeds N`, `--model`, `--max-turns`, `--build-only`, `--dry-run` |
| `adc.py` | `status\|run\|write\|improve --setting S [--gpus IDS] [--work DIR]`: writes the initial privileged code (`write_initial_code.py`), then, at ≥97% held-out, runs `improve.py --make-initial`; `status` prints the next command |

`--dry-run` prints the underlying adapter and trainer commands. Push spec: `STEP:hand|object:MM[:DIR[:STEPS]]`.
