"""BC-RNN / BC-Transformer (robomimic, low-dim), called by policies/train.py --policy bcrnn|bctransformer.

Reads robomimic HDF5 files directly and runs robomimic's own trainer (robomimic.scripts.train.train) in-process
with the fixed recipe (policies/recipes/bcrnn_robomimic.yaml, policies/recipes/bctransformer_mimicgen.yaml). Needs robomimic 0.3.x
and torch; the simulator is not needed to train.

RUN_DIR layout:
    policy.json                     policy, data, resolved recipe, seed, steps
    config.json                      the robomimic config that was trained
    robomimic/bcrnn/<time>/          robomimic's own output (logs, tensorboard, models/)
    checkpoints/epoch_<E>.pth        symlinks, every 10% of training
    checkpoints/last.pth             symlink to the final epoch
    data_merged.hdf5                 only when several --data paths are given
    DONE                             written after the last checkpoint exists
"""

from __future__ import annotations

import glob
import json
import os
import time
from pathlib import Path

import h5py
import yaml

RECIPES = Path(__file__).resolve().parents[1] / "recipes"
RECIPE_FILE = {"bcrnn": "bcrnn_robomimic", "bctransformer": "bctransformer_mimicgen"}


def load_recipe(opts, arch="bcrnn", data_path=None):
    """Recipe yaml, then the benchmark's overrides (chosen from the data's env_name), then --opt items."""
    recipe = yaml.safe_load(open(RECIPES / f"{RECIPE_FILE.get(arch, arch)}.yaml"))
    if data_path and recipe.get("benchmark_overrides"):
        with h5py.File(data_path, "r") as f:
            env_name = json.loads(f["data"].attrs["env_args"])["env_name"]
        bench = "robomimic" if env_name in recipe.get("robomimic_envs", []) else "mimicgen"
        recipe["benchmark"] = bench
        recipe["robomimic"].update(recipe["benchmark_overrides"].get(bench) or {})
    for item in opts or []:
        if "=" not in item:
            raise SystemExit(f"--opt expects KEY=VALUE, got {item!r}")
        key, value = item.split("=", 1)
        value = yaml.safe_load(value)
        if key.startswith("robomimic."):
            recipe["robomimic"][key[len("robomimic."):]] = value
        elif key in recipe:
            recipe[key] = value
        else:  # bare robomimic key
            recipe["robomimic"][key] = value
    return recipe


def robots_in(path):
    with h5py.File(path, "r") as f:
        demo = next(iter(f["data"]))
        keys = list(f["data"][demo]["obs"].keys())
    return sorted({k.split("_")[0] for k in keys if k.startswith("robot") and k.split("_")[0][5:].isdigit()})


def auto_low_dim_keys(path, with_object=True):
    keys = []
    for r in robots_in(path):
        keys += [f"{r}_eef_pos", f"{r}_eef_quat", f"{r}_gripper_qpos"]
    return keys + (["object"] if with_object else [])


def image_keys_and_size(path):
    with h5py.File(path, "r") as f:
        obs = f["data"][next(iter(f["data"]))]["obs"]
        keys = sorted(k for k in obs if k.endswith("_image"))
        return keys, (int(obs[keys[0]].shape[1]) if keys else None)


def merge(paths, out, keys):
    """Concatenate demos of several robomimic HDF5 files (actions, states, rewards, dones, low-dim obs)."""
    tmp = out + ".tmp"
    with h5py.File(tmp, "w") as fo:
        g = fo.create_group("data")
        n, total = 0, 0
        for p in paths:
            with h5py.File(p, "r") as fi:
                if "env_args" not in g.attrs:
                    g.attrs["env_args"] = fi["data"].attrs["env_args"]
                for d in sorted(fi["data"], key=lambda s: int(s.split("_")[-1])):
                    di, do = fi["data"][d], g.create_group(f"demo_{n}")
                    for k, v in di.attrs.items():
                        do.attrs[k] = v
                    do.attrs["source"] = f"{p}:{d}"
                    for k in ("actions", "states", "rewards", "dones"):
                        if k in di:
                            fi.copy(di[k], do, k)
                    o = do.create_group("obs")
                    for k in keys:
                        fi.copy(di["obs"][k], o, k)
                    total += di["actions"].shape[0]
                    n += 1
        g.attrs["total"] = total
    os.replace(tmp, out)
    return out


def run(args) -> int:
    import numpy as np
    import torch
    import robomimic.utils.torch_utils as TorchUtils
    from robomimic.config import config_factory
    from robomimic.scripts.train import train as rm_train

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    recipe = load_recipe(args.opt, args.arch, data_path=os.path.abspath(args.data.split(",")[0]))
    steps = args.steps or recipe["steps"]
    spe = int(recipe["steps_per_epoch"])
    num_epochs = max(1, steps // spe)
    every = max(1, int(round(num_epochs * float(recipe["save_every_frac"]))))

    data = [os.path.abspath(p) for p in args.data.split(",") if p]
    keys = recipe["low_dim_keys"]
    if keys in ("auto", "auto_proprio"):
        keys = auto_low_dim_keys(data[0], with_object=(keys == "auto"))
    rgb, size = [], None
    if recipe.get("rgb_keys"):
        rgb, size = image_keys_and_size(data[0])
        if recipe["rgb_keys"] != "auto":
            rgb = list(recipe["rgb_keys"])
        if not rgb:
            raise SystemExit(f"{data[0]} has no obs/*_image keys; render images first (render_images.py)")
    if len(data) > 1:
        path = merge(data, str(out / "data_merged.hdf5"), keys + rgb)
    else:
        path = data[0]

    config = config_factory("bc")
    with config.unlocked():
        for key, value in recipe["robomimic"].items():
            node = config
            parts = key.split(".")
            for part in parts[:-1]:
                node = getattr(node, part)  # unlocked: creates free-form *_kwargs sub-configs
            if parts[-1] not in node and "kwargs" not in key:
                raise SystemExit(f"robomimic config has no key {key}")
            setattr(node, parts[-1], value)
        config.train.data = path
        config.train.output_dir = str(out / "robomimic")
        config.train.seed = int(args.seed)
        config.train.num_epochs = num_epochs
        config.experiment.name = "bcrnn"
        config.experiment.epoch_every_n_steps = spe
        config.experiment.save.every_n_epochs = every
        config.experiment.save.every_n_seconds = None
        config.experiment.save.epochs = [num_epochs]
        config.observation.modalities.obs.low_dim = list(keys)
        config.observation.modalities.obs.rgb = list(rgb)
        if rgb:
            crop = recipe.get("crop", "auto")
            crop = int(round(0.9 * size)) if crop == "auto" else int(crop)
            config.observation.encoder.rgb.obs_randomizer_kwargs.crop_height = crop
            config.observation.encoder.rgb.obs_randomizer_kwargs.crop_width = crop
    config.lock()

    json.dump(json.loads(config.dump()), open(out / "config.json", "w"), indent=1)
    meta = dict(arch=args.arch, rgb_keys=rgb, image_size=size, data=data, train_file=path, seed=args.seed, steps=num_epochs * spe,
                num_epochs=num_epochs, save_every_epochs=every, low_dim_keys=keys, recipe=recipe,
                started=time.strftime("%Y-%m-%d %H:%M:%S"),
                gpu=(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"),
                torch=torch.__version__)
    json.dump(meta, open(out / "policy.json", "w"), indent=1)

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = TorchUtils.get_torch_device(try_to_use_cuda=True)
    rm_train(config, device=device)

    # stable checkpoint names
    ck = out / "checkpoints"
    ck.mkdir(exist_ok=True)
    found = {}
    for f in glob.glob(str(out / "robomimic" / "bcrnn" / "*" / "models" / "model_epoch_*.pth")):
        e = int(Path(f).stem.split("_")[2])
        found[e] = f
    for e, f in sorted(found.items()):
        link = ck / f"epoch_{e:04d}.pth"
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(os.path.relpath(f, ck))
    if num_epochs not in found:
        raise SystemExit(f"final checkpoint for epoch {num_epochs} not found in {out}")
    last = ck / "last.pth"
    if last.is_symlink() or last.exists():
        last.unlink()
    last.symlink_to(f"epoch_{num_epochs:04d}.pth")
    meta["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    json.dump(meta, open(out / "policy.json", "w"), indent=1)
    (out / "DONE").write_text(meta["finished"] + "\n")
    return 0
