# Reproduction of the released checkpoints

## Evaluate or reproduce one policy

Install the setting's benchmark ([installation guide](install.md)); `python` is that environment's interpreter, e.g.
`envs/mimicgen/bin/python`. Every script takes `--setting` for the other settings and `--help` for its options.

```bash
# evaluate a released policy on its held-out scenes (--video DIR also saves rollout videos, robomimic and MimicGen)
python scripts/download.py --setting mimicgen_coffee_act --column final_code
python scripts/eval.py --setting mimicgen_coffee_act \
    --run downloads/mimicgen_coffee_act/final_code --out coffee.json

# reproduce a policy from its final code: collect demonstrations, train, evaluate
python scripts/collect.py --setting mimicgen_coffee_act --out data/coffee
python scripts/train.py --setting mimicgen_coffee_act --data data/coffee --out runs/coffee
python scripts/eval.py --setting mimicgen_coffee_act --run runs/coffee --out coffee_repro.json
```

All released checkpoints and demonstrations are listed in [scripts/release/README.md](../scripts/release/README.md).

## All released checkpoints

Each released checkpoint is downloaded with `scripts/download.py` and evaluated on its full held-out scene set with
the paper's protocol (actions per chunk, checkpoint, held-out scene file) by `scripts/reproduce_checkpoints.py`,
which compares with the paper's number and reports a 95% Wilson interval of the reproduced success rate.

```bash
python scripts/download.py --setting S --what checkpoints --out downloads
python scripts/reproduce_checkpoints.py --setting S --downloads downloads --out repro --gpu 0 --workers 4
```

| Setting | Column | Paper | Reproduced | 95% interval | Within interval |
|---|---|---:|---:|---|---|
| `robomimic_square_bcrnn` | initial code data | 0.0 | 0/200 = 0.0 | 0.0-1.9 | yes |
| `robomimic_square_bcrnn` | final code data | 100.0 | 200/200 = 100.0 | 98.1-100.0 | yes |
| `mimicgen_three_piece_assembly_bctransformer` | benchmark data | 11.5 | 23/200 = 11.5 | 7.8-16.7 | yes |
| `mimicgen_three_piece_assembly_bctransformer` | initial code data | 15.5 | 36/200 = 18.0 | 13.3-23.9 | yes |
| `mimicgen_three_piece_assembly_bctransformer` | final code data | 97.0 | 194/200 = 97.0 | 93.6-98.6 | yes |
| `robotwin_pick_dual_bottles_dp` | initial code data | 85.5 | 171/200 = 85.5 | 80.0-89.7 | yes |
| `robotwin_pick_dual_bottles_dp` | final code data | 100.0 | 200/200 = 100.0 | 98.1-100.0 | yes |
| `mimicgen_kitchen_dp` | benchmark data | 61.0 | 130/200 = 65.0 | 58.2-71.3 | yes |
| `mimicgen_kitchen_dp` | initial code data | 33.5 | 68/200 = 34.0 | 27.8-40.8 | yes |
| `mimicgen_kitchen_dp` | final code data | 98.0 | 195/200 = 97.5 | 94.3-98.9 | yes |
| `yamlab_put_pot_on_cooktop_dp` | benchmark data | 42.0 | 86/200 = 43.0 | 36.3-49.9 | yes |
| `yamlab_put_pot_on_cooktop_dp` | initial code data | 2.5 | 3/200 = 1.5 | 0.5-4.3 | yes |
| `yamlab_put_pot_on_cooktop_dp` | final code data | 97.5 | 197/200 = 98.5 | 95.7-99.5 | yes |
| `aloha_insertion_act` | initial code data | 37.0 | 75/200 = 37.5 | 31.1-44.4 | yes |
| `aloha_insertion_act` | final code data | 99.5 | 200/200 = 100.0 | 98.1-100.0 | yes |
| `mimicgen_coffee_act` | benchmark data | 45.0 | 93/200 = 46.5 | 39.7-53.4 | yes |
| `mimicgen_coffee_act` | initial code data | 42.5 | 80/200 = 40.0 | 33.5-46.9 | yes |
| `mimicgen_coffee_act` | final code data | 98.5 | 197/200 = 98.5 | 95.7-99.5 | yes |
| `vabar_scissor_hanging_act` | benchmark data | 13.5 | 28/200 = 14.0 | 9.9-19.5 | yes |
| `vabar_scissor_hanging_act` | initial code data | 8.5 | 19/200 = 9.5 | 6.2-14.4 | yes |
| `vabar_scissor_hanging_act` | final code data | 97.0 | 195/200 = 97.5 | 94.3-98.9 | yes |
| `maniskill_lift_peg_upright_act` | benchmark data | 51.5 | 103/200 = 51.5 | 44.6-58.3 | yes |
| `maniskill_lift_peg_upright_act` | initial code data | 97.0 | 193/200 = 96.5 | 93.0-98.3 | yes |
| `maniskill_lift_peg_upright_act` | final code data | 98.0 | 196/200 = 98.0 | 95.0-99.2 | yes |
| `robosimstudio_insert_plate_act` | initial code data | 16.0 | not yet re-evaluated | | |
| `robosimstudio_insert_plate_act` | final code data | 95.0 | not yet re-evaluated | | |
| `robosimstudio_tape_in_drawer_act` | initial code data | 6.5 | not yet re-evaluated | | |
| `robosimstudio_tape_in_drawer_act` | final code data | 97.5 | not yet re-evaluated | | |
| `libero_long_smolvla` | benchmark data | 71.4 | not yet re-evaluated | | |
| `libero_long_smolvla` | initial code data | 33.4 | 154/500 = 30.8 | 26.9-35.0 | yes |
| `libero_long_smolvla` | final code data | 93.6 | 473/500 = 94.6 | 92.3-96.3 | yes |
| `robotwin_5task_pi05` | benchmark data | 47.6 | 128/250 = 51.2 | 45.0-57.3 | yes |
| `robotwin_5task_pi05` | initial code data | 82.8 | 204/250 = 81.6 | 76.3-85.9 | yes |
| `robotwin_5task_pi05` | final code data | 96.8 | 245/250 = 98.0 | 95.4-99.1 | yes |

29 of 29 re-evaluated columns reproduce within their 95% intervals. Each benchmark ran in the environment its
`setup/<benchmark>.sh` builds or in the benchmark's environment of the paper's runs, one evaluation per GPU. Table rows
are produced by `python scripts/reproduce_checkpoints.py --table OUT/reproduction.jsonl ...` over the
reproduction.jsonl files of all machines.

The benchmark-data checkpoints of *robomimic Square* (69.0), *ALOHA sim Insertion* (22.5), *RoboTwin 2.0 Pick Dual
Bottles* (41.5) and *LIBERO-Long* (71.4), and the four checkpoints of *RoboSimStudio Insert Plate* and *RoboSimStudio
Tape in Drawer*, are released but not yet re-evaluated with this script.
