# Release files

Checkpoints and demonstrations are hosted on Hugging Face, in
[`xinyue-zhu/agentic-data-curation`](https://huggingface.co/xinyue-zhu/agentic-data-curation) and
[`xinyue-zhu/agentic-data-curation-demos`](https://huggingface.co/datasets/xinyue-zhu/agentic-data-curation-demos)
(named in [`config.yaml`](config.yaml)). `upload_manifest.json` lists every item: target repository and path,
size, number of demonstrations, how many were used for training, and the sha256 of the main weights file
where available.

What is released per setting:

- **Checkpoints**: the policies behind the benchmark-data (for settings with published benchmark data),
  initial-code-data and final-code-data columns. Weights only, no optimizer state.
- **Demonstrations**: the initial code data and the final code data. Benchmark data are not
  re-uploaded; use the official releases.
- **Optional images**: rendered camera frames for settings whose image files are large. They can be
  regenerated from the recorded simulator states with each benchmark's render step.

| Setting | Checkpoints (GB) | Demos (GB) | Optional images (GB) |
|---|---:|---:|---:|
| robomimic_square_bcrnn | 0.0 | 0.1 | 0.0 |
| mimicgen_three_piece_assembly_bctransformer | 0.2 | 1.7 | 0.0 |
| robotwin_pick_dual_bottles_dp | 4.6 | 1.2 | 0.0 |
| mimicgen_kitchen_dp | 3.2 | 6.2 | 0.0 |
| yamlab_put_pot_on_cooktop_dp | 3.2 | 0.8 | 0.0 |
| aloha_insertion_act | 1.0 | 0.2 | 256.7 |
| mimicgen_coffee_act | 0.8 | 0.8 | 34.0 |
| vabar_scissor_hanging_act | 0.8 | 0.1 | 121.1 |
| maniskill_lift_peg_upright_act | 0.8 | 4.5 | 0.0 |
| robosimstudio_insert_plate_act | 0.5 | 0.3 | 278.3 |
| robosimstudio_tape_in_drawer_act | 0.5 | 0.2 | 198.0 |
| libero_long_smolvla | 3.6 | 4.7 | 20.8 |
| robotwin_5task_pi05 | 37.3 | 15.3 | 0.0 |
| **Total** | **56.6** | **36.1** | **909.0** |

Total without optional images: 92.7 GB; with them: 1001.7 GB.

The image files of *RoboSimStudio Insert Plate* and *RoboSimStudio Tape in Drawer* are listed in the manifest with
`"uploaded": false` and are not hosted. Their demonstrations on Hugging Face hold the actions, the joint state, the
object poses and the program step of every frame, and `scripts/collect.py` collects them again with camera images.

## Uploading

`upload.py` needs `huggingface_hub` and a sources file that maps each item id to its location on the
machine running the script (not part of the repository). Items not present on that machine are skipped.

```bash
python scripts/release/upload.py --sources sources.local.json --dry-run
python scripts/release/upload.py --sources sources.local.json --only mimicgen_coffee_act
python scripts/release/upload.py --sources sources.local.json --with-images
```

Repositories are created private unless `--public` is given.
