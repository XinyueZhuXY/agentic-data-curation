"""Diffusion Policy / SmolVLA training through LeRobot 0.4.4 (``lerobot-train``), called by policies/train.py.

Builds the lerobot-train command line from the fixed recipe (policies/recipes/dp_lerobot.yaml, policies/recipes/smolvla_libero.yaml)
plus ``--opt`` overrides, and runs it in this interpreter's environment.

Data: each ``--data`` item is a local LeRobot v3 dataset directory (made by policies/to_lerobot.py or downloaded
from the Hub) or ``hf:<org>/<name>`` for a Hub dataset. Several items are merged into RUN_DIR/data_merged first
(lerobot aggregate_datasets).

Layout of RUN_DIR:
    policy.json                      policy, data, resolved recipe, seed, steps, command
    train/checkpoints/<step>/pretrained_model   every 10% of training
    train/checkpoints/last -> <final step>
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

RECIPES = Path(__file__).resolve().parents[1] / "recipes"
DEFAULT_RECIPE = {"dp": "dp_lerobot", "smolvla": "smolvla_libero"}


def _fmt(value) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(value)
    return str(value)


def load_recipe(arch: str, opts: list[str], steps: int | None = None) -> dict:
    """The recipe policies/recipes/<name>.yaml named by ``--opt recipe=NAME`` (default: the policy's), plus the other ``--opt``
    overrides. A recipe with ``_reference_steps: N`` (its official
    length) gets its step-based LR schedule (warm-up, decay) scaled by steps/N, so a shorter or longer run is the same
    recipe at that length; keys starting with ``_`` are not passed to lerobot-train."""
    name = next((i.split("=", 1)[1] for i in opts if i.startswith("recipe=")), DEFAULT_RECIPE.get(arch, arch))
    opts = [i for i in opts if not i.startswith("recipe=")]
    recipe = yaml.safe_load((RECIPES / f"{name}.yaml").read_text()) or {}
    ref = recipe.pop("_reference_steps", None)
    if ref and steps:
        for key, default in (("policy.scheduler_warmup_steps", recipe.pop("_warmup_steps", None)),
                             ("policy.scheduler_decay_steps", recipe.pop("_decay_steps", None))):
            if default is not None:
                recipe[key] = max(1, round(int(default) * steps / int(ref)))
    recipe = {k: v for k, v in recipe.items() if not str(k).startswith("_")}
    recipe["_recipe_file"] = name
    for item in opts:
        if "=" not in item:
            raise SystemExit(f"--opt expects KEY=VALUE, got {item!r}")
        key, value = item.split("=", 1)
        if key == "policy.path":
            recipe.pop("policy.type", None)
        recipe[key] = yaml.safe_load(value) if value not in ("",) else value
    return recipe


def _one(item: str) -> tuple[str, str | None]:
    if item.startswith("hf:"):
        return item[3:], None
    path = Path(item).expanduser().resolve()
    if not (path / "meta" / "info.json").is_file():
        raise SystemExit(f"not a LeRobot v3 dataset (no meta/info.json): {path}")
    return f"local/{path.name}", str(path)


def resolve_data(items: list[str], run_dir: Path) -> tuple[str, str | None, list[str], list[int] | None]:
    """Return (repo_id, root, camera keys, episode filter or None) for lerobot-train.

    One dataset, or several merged (aggregate_datasets, video streams copied, not re-encoded).
    """
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata

    episodes = None
    resolved = [_one(item) for item in items]
    if len(resolved) > 1:
        from lerobot.datasets.aggregate import aggregate_datasets

        merged = run_dir / "data_merged"
        if not (merged / "meta" / "info.json").is_file():
            if any(root is None for _, root in resolved):
                raise SystemExit("merging Hub datasets is not supported; download them first")
            aggregate_datasets(repo_ids=[r for r, _ in resolved], aggr_repo_id="local/data_merged",
                               roots=[Path(root) for _, root in resolved], aggr_root=merged)
            # keep to_lerobot.py's description (state keys, cameras) for the eval loaders
            for _, src in resolved:
                if (Path(src) / "dataset_meta.json").is_file():
                    meta = json.loads((Path(src) / "dataset_meta.json").read_text())
                    meta["merged_from"] = [r for _, r in resolved]
                    (merged / "dataset_meta.json").write_text(json.dumps(meta, indent=2))
                    break
        repo_id, root = "local/data_merged", str(merged)
    else:
        repo_id, root = resolved[0]
    meta = LeRobotDatasetMetadata(repo_id, root=root)
    cameras = [k for k, ft in meta.features.items() if ft["dtype"] in ("video", "image")]
    return repo_id, root, cameras, episodes


def num_processes(value) -> int:
    """``_num_processes``: an int, or "auto" = one process per GPU in CUDA_VISIBLE_DEVICES."""
    if str(value).strip().lower() == "auto":
        return max(1, len([x for x in os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",") if x.strip() != ""]))
    return int(value or 1)


def build_command(args, recipe: dict, repo_id: str, root: str | None, cameras: list[str],
                  episodes: list[int] | None = None) -> list[str]:
    run_dir = Path(args.out).resolve()
    recipe = dict(recipe)
    if args.arch == "smolvla" and "rename_map" not in recipe:
        recipe["rename_map"] = {cam: f"observation.images.camera{i + 1}" for i, cam in enumerate(cameras[:3])}
    # ``--opt _num_processes=N`` (N > 1): one training on N GPUs of this machine with data parallel (accelerate, DDP);
    # ``batch_size`` stays the effective batch and is split into N per-process batches (e.g. 2 x 16 = 32).
    # lerobot-train steps the LR schedule once per optimizer step.
    nproc = num_processes(recipe.pop("_num_processes", 1))
    # ``--opt _save_freq=S``: save every S steps (default: ten checkpoints per training, any of which may be evaluated)
    save_freq = int(recipe.pop("_save_freq", 0) or max(1, args.steps // 10))
    launch = [sys.executable, "-m", "lerobot.scripts.lerobot_train"]
    if nproc > 1:
        bs = int(recipe.get("batch_size", 8))
        if bs % nproc:
            raise SystemExit(f"batch_size {bs} is not divisible by _num_processes {nproc}")
        recipe["batch_size"] = bs // nproc
        launch = [sys.executable, "-m", "accelerate.commands.launch", "--multi_gpu", f"--num_processes={nproc}",
                  "--num_machines=1", "--mixed_precision=no", "--dynamo_backend=no",
                  f"--main_process_port={29500 + (os.getpid() % 1000)}", "-m", "lerobot.scripts.lerobot_train"]
    cmd = [*launch,
           f"--dataset.repo_id={repo_id}",
           f"--output_dir={run_dir / 'train'}",
           f"--job_name={run_dir.name}",
           f"--steps={args.steps}",
           f"--seed={args.seed}",
           f"--save_freq={save_freq}",
           "--wandb.enable=false",
           "--policy.push_to_hub=false",
           "--policy.device=cuda"]
    if root:
        cmd.append(f"--dataset.root={root}")
    if episodes is not None:
        cmd.append(f"--dataset.episodes={json.dumps(episodes)}")
    for key, value in recipe.items():
        if not key.startswith("_"):
            cmd.append(f"--{key}={_fmt(value)}")
    return cmd


def run(args) -> int:
    run_dir = Path(args.out).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "train").exists():
        raise SystemExit(f"{run_dir / 'train'} exists; use a new --out (resume is not wired up)")
    recipe = load_recipe(args.arch, args.opt, args.steps)
    items = [x for x in args.data.split(",") if x]
    repo_id, root, cameras, episodes = resolve_data(items, run_dir)
    cmd = build_command(args, recipe, repo_id, root, cameras, episodes)
    info = {"arch": args.arch, "data": items, "dataset": {"repo_id": repo_id, "root": root, "cameras": cameras,
                                                          "n_episodes_filter": None if episodes is None else len(episodes)},
            "steps": args.steps, "seed": args.seed, "recipe": recipe,
            "num_processes": num_processes(recipe.get("_num_processes", 1)), "opts": args.opt, "command": cmd,
            "started": time.strftime("%Y-%m-%d %H:%M:%S"),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
    (run_dir / "policy.json").write_text(json.dumps(info, indent=2))
    print(" ".join(cmd), flush=True)
    rc = subprocess.call(cmd)
    info.update(finished=time.strftime("%Y-%m-%d %H:%M:%S"), returncode=rc)
    (run_dir / "policy.json").write_text(json.dumps(info, indent=2))
    return rc
