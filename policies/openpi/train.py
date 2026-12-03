"""pi0.5 full fine-tune on RoboTwin data (RoboTwin's policy/pi05 config pi05_aloha_full_base), one multi-task policy.

  python -m policies.train --policy pi05 --data D1[:K][@t1+t2],D2... --out RUN --steps 40000 --seed 101 \
      [--opt tasks=click_bell+turn_switch+move_can_pot+pick_dual_bottles+blocks_ranking_size]

Every data dir D holds D/rt_raw/<task>/demo_clean/{data/episode<i>.hdf5, instructions/episode<i>.json} (RoboTwin's own
data layout, written by benchmarks/robotwin/prepare_pi05.py). ':K' keeps the first K episodes of each task of D,
'@t1+t2' only those tasks; --opt tasks=... (or $RT_TASKS) restricts every data set to those tasks (default: all
tasks present). Pipeline (RoboTwin's pi05 path):
1. process_data.py per (D, task) = policy/pi05 scripts/process_data.py (identical on unperturbed demos; pushed or
   noised steps get the privileged code's commanded target as label);
2. RoboTwin's examples/aloha_real/convert_aloha_data_to_lerobot_robotwin.py over all of them -> one LeRobot set;
3. openpi compute_norm_stats on it;
4. openpi scripts/train.py with config pi05_aloha_full_base (full fine-tune: every weight of pi05_base trained, no
   freeze filter; global batch 64, FSDP over $PI05_FSDP_DEVICES GPUs (default 4), AdamW, cosine 2.5e-5 -> 2.5e-6,
   EMA 0.99, action horizon 50; policies/recipes/pi05_robotwin_full.yaml) with only these changes: the data (repo id), seed,
   length S (default 40,000). Length rule: warm-up round(1000 * S / 30,000), cosine decay over S steps; peak and
   floor unchanged.
Steps 1-3 go to a content-addressed cache ($PI05_PREP_CACHE/<key>, default RUN/prep), so trainings on the same demos
reuse the set. Checkpoint: params + assets of the final step -> RUN/ckpt/step_<S>/ (evaluate with
benchmarks/robotwin/eval.py --task multitask --ckpt RUN/ckpt/step_<S>).

Environment: OPENPI_ROOT = RoboTwin's policy/pi05 (openpi fork, `uv sync`ed .venv; default $ROBOTWIN_ROOT/policy/pi05),
patched once with policies/openpi/patch_openpi.py; OPENPI_PYTHON (default $OPENPI_ROOT/.venv/bin/python);
HF_LEROBOT_HOME (LeRobot sets, default RUN/lerobot), OPENPI_DATA_HOME (pi05_base weights cache).
"""
from __future__ import annotations

import concurrent.futures as cf
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROBOTWIN_ROOT = Path(os.path.expanduser(os.environ.get("ROBOTWIN_ROOT", "RoboTwin"))).resolve()
OPENPI_ROOT = Path(os.path.expanduser(os.environ.get("OPENPI_ROOT", str(ROBOTWIN_ROOT / "policy" / "pi05")))).resolve()
OPENPI_PYTHON = os.environ.get("OPENPI_PYTHON", str(OPENPI_ROOT / ".venv" / "bin" / "python"))
BASE_CONFIG = "pi05_aloha_full_base"   # full fine-tune
STEPS = 40_000
TASKS = ("click_bell", "place_mouse_pad", "turn_switch", "stamp_seal", "move_can_pot", "move_pillbottle_pad",
         "pick_dual_bottles", "handover_block", "place_bread_basket", "blocks_ranking_size")
PREP_VERSION = "rt-prep-v1"   # part of the cache key


def parse_spec(spec: str):
    tasks = None
    if "@" in spec:
        spec, t = spec.split("@", 1)
        tasks = [x for x in t.replace("+", ",").split(",") if x]
    k = None
    if ":" in spec and spec.rsplit(":", 1)[1].isdigit():
        spec, k = spec.rsplit(":", 1)
        k = int(k)
    return Path(spec), k, tasks


def opt(args, key, default=None):
    for o in getattr(args, "opt", None) or []:
        if o.startswith(key + "="):
            return o.split("=", 1)[1]
    return default


def collect_jobs(args):
    """(source demo_clean dir, processed folder name, first K) per (data set, task) of --data, in a fixed order."""
    active = {t for t in (opt(args, "tasks") or os.environ.get("RT_TASKS", "")).replace(",", "+").split("+") if t}
    bad = active - set(TASKS)
    if bad:
        raise SystemExit(f"unknown tasks {sorted(bad)}")
    jobs = []
    for spec in args.data.split(","):
        d, k, tasks = parse_spec(spec)
        raw = d / "rt_raw"
        if not raw.is_dir():
            raise SystemExit(f"{d} has no rt_raw/ (run benchmarks/robotwin/prepare_pi05.py first)")
        for t in sorted(os.listdir(raw)):
            if t not in TASKS or (tasks and t not in tasks) or (active and t not in active):
                continue
            jobs.append((str(raw / t / "demo_clean"), f"{d.name}__{t}", k))
    return jobs


def content_key(jobs) -> str:
    """Hash of exactly what the training set is built from: every episode file (real path, size, mtime) and its
    instructions, in processing order, plus the pipeline version."""
    h = hashlib.sha256(PREP_VERSION.encode())
    for src, name, k in jobs:
        n = len([f for f in os.listdir(os.path.join(src, "data")) if f.endswith(".hdf5")])
        n = n if k is None else min(n, k)
        h.update(f"|{name}|{n}".encode())
        for i in range(n):
            ep = os.path.realpath(os.path.join(src, "data", f"episode{i}.hdf5"))
            st = os.stat(ep)
            h.update(f"{ep}:{st.st_size}:{int(st.st_mtime)}".encode())
            h.update(open(os.path.join(src, "instructions", f"episode{i}.json"), "rb").read())
    return h.hexdigest()[:20]


def _env(cache: Path, out: Path):
    return dict(os.environ, HF_LEROBOT_HOME=os.environ.get("HF_LEROBOT_HOME", str(out / "lerobot")),
                HF_DATASETS_CACHE=str(cache / "hf_datasets"), WANDB_MODE="offline",
                XLA_PYTHON_CLIENT_MEM_FRACTION=os.environ.get("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.9"))


def prepare(jobs, key: str, cdir: Path, out: Path) -> dict:
    """Steps 1-3 of the pipeline into cdir (LeRobot set rt_cache/<key> + its norm stats), under a lock."""
    import fcntl
    sys.path.insert(0, str(HERE))
    import process_data
    cdir.mkdir(parents=True, exist_ok=True)
    with open(cdir / ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (cdir / "done").exists():
            print(f"prep cache: reuse {key}", flush=True)
            return json.load(open(cdir / "counts.json"))
        proc = cdir / "processed"
        shutil.rmtree(proc, ignore_errors=True)
        proc.mkdir(parents=True)
        counts = {}
        args3 = [(src, str(proc / name), k) for src, name, k in jobs]
        with cf.ProcessPoolExecutor(max_workers=min(32, os.cpu_count() or 8)) as ex:
            for (src, dst, k), n in zip(args3, ex.map(process_data.transform_task, *zip(*args3))):
                counts[os.path.basename(dst)] = n
        total = sum(counts.values())
        print(f"processed {total} episodes: {counts}", flush=True)
        if total == 0:
            raise SystemExit("no episodes")
        repo = f"rt_cache/{key}"
        env = _env(cdir, out)
        shutil.rmtree(Path(env["HF_LEROBOT_HOME"]) / repo, ignore_errors=True)
        subprocess.run([OPENPI_PYTHON, str(OPENPI_ROOT / "examples/aloha_real/convert_aloha_data_to_lerobot_robotwin.py"),
                        "--raw_dir", str(proc), "--repo_id", repo], cwd=str(OPENPI_ROOT), env=env, check=True)
        shutil.rmtree(proc, ignore_errors=True)
        # norm stats on CPUs only (JAX would otherwise reserve most of every visible GPU)
        (cdir / "driver.py").write_text(DRIVER)
        subprocess.run([OPENPI_PYTHON, str(cdir / "driver.py"), "stats", BASE_CONFIG, repo, key, "1", "0",
                        str(cdir)], cwd=str(OPENPI_ROOT), env=dict(env, CUDA_VISIBLE_DEVICES="", JAX_PLATFORMS="cpu"),
                       check=True)
        json.dump({"episodes": counts, "total": total, "repo_id": repo}, open(cdir / "counts.json", "w"), indent=1)
        (cdir / "done").write_text(PREP_VERSION)
    return json.load(open(cdir / "counts.json"))


def run(args) -> int:
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    name = out.name
    steps, seed = int(args.steps or STEPS), int(args.seed)
    jobs = collect_jobs(args)
    key = content_key(jobs)
    cdir = Path(os.path.expanduser(os.environ["PI05_PREP_CACHE"])) / key if os.environ.get("PI05_PREP_CACHE") \
        else out / "prep" / key
    t0 = time.time()
    counts = prepare(jobs, key, cdir, out)
    print(f"data ready (key {key}) in {time.time() - t0:.0f} s", flush=True)
    if opt(args, "prepare_only"):
        return 0
    json.dump({"episodes": counts["episodes"], "total": counts["total"], "prep_key": key},
              open(out / "data_used.json", "w"), indent=1)
    repo = counts["repo_id"]
    work = out / "work"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    shutil.copytree(cdir / "assets", work / "assets")   # the data's norm stats
    driver = work / "driver.py"
    driver.write_text(DRIVER)
    rc = subprocess.run([OPENPI_PYTHON, str(driver), "train", BASE_CONFIG, repo, name, str(steps), str(seed),
                         str(work)], cwd=str(OPENPI_ROOT), env=_env(cdir, out)).returncode
    if rc != 0:
        return rc
    src = work / "checkpoints" / BASE_CONFIG / name / str(steps)
    if not (src / "params").is_dir():
        print(f"missing checkpoint {steps}", flush=True)
        return 1
    dst = out / "ckpt" / f"step_{steps}"
    dst.mkdir(parents=True, exist_ok=True)
    for part in ("params", "assets", "_CHECKPOINT_METADATA"):
        if (src / part).is_dir():
            shutil.copytree(src / part, dst / part, dirs_exist_ok=True)
        elif (src / part).exists():
            shutil.copy2(src / part, dst / part)
    json.dump({"config": BASE_CONFIG, "repo_id": repo, "steps": steps, "seed": seed, "prep_key": key,
               "length_rule": "warm-up 1000*S/30000, cosine decay over S"},
              open(out / "pi05.json", "w"), indent=1)
    shutil.rmtree(work, ignore_errors=True)   # optimizer state; the LeRobot set stays in the prep cache
    return 0


DRIVER = r'''
import dataclasses, os, sys


def main():
    sys.path.insert(0, "scripts")
    import openpi.training.config as _config
    mode, base, repo, name, steps, seed, scratch = sys.argv[1:8]
    steps, seed = int(steps), int(seed)
    b = _config.get_config(base)
    cfg = dataclasses.replace(
        b, exp_name=name, seed=seed, num_train_steps=steps, overwrite=True, wandb_enabled=False,
        data=dataclasses.replace(b.data, repo_id=repo),
        lr_schedule=dataclasses.replace(b.lr_schedule,
                                        warmup_steps=max(1, round(b.lr_schedule.warmup_steps * steps / 30000)),
                                        decay_steps=steps),
        assets_base_dir=f"{scratch}/assets", checkpoint_base_dir=f"{scratch}/checkpoints", keep_period=None,
        # intermediate saves are crash insurance only (the final step is always saved and is the one returned)
        save_interval=10000,
        # full fine-tune: parameters and optimizer state sharded over the GPUs (the global batch is unchanged)
        fsdp_devices=int(os.environ.get("PI05_FSDP_DEVICES", "4")),
        # data-loader workers only feed the same batches faster (same sampler, batch, schedule)
        num_workers=int(os.environ.get("PI05_NUM_WORKERS", "8")))
    if mode == "stats":   # norm stats of the data set -> <scratch>/assets/<config>/<repo>/norm_stats.json
        import compute_norm_stats
        _config.get_config = lambda n: cfg
        compute_norm_stats.main(base)
        return
    import train      # the norm stats are already in <scratch>/assets
    train.main(cfg)


if __name__ == "__main__":   # the data loaders spawn workers that re-import this file
    main()
'''


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--opt", nargs="*", default=[], action="extend", metavar="KEY=VALUE")
    sys.exit(run(ap.parse_args()))
