#!/usr/bin/env python3
"""Collect a setting's training data from its privileged code and convert it for the policy.

    python scripts/collect.py --setting ID --out DATA_DIR [--program DIR] [--n N] [--noise SIGMA]
                              [--push SPEC ...] [--push-share P] [--seed-start S] [--workers K] [--dry-run]

Default: the final data of the setting (scripts/settings.py: one or more collections from the final privileged code,
privileged_code/ID/final, mixed), then the setting's conversion step. Any of --n / --noise / --push gives a single
collection with those values instead. Collection k draws its scenes from its own seed_start in settings.py, else from
--seed-start + k * 50,000 (a given --seed-start applies to every collection). Writes DATA_DIR/demo.hdf5 and the
policy's training input (DATA_DIR/<train_input>, printed at the end); the native episodes of several collections
(DATA_DIR/part<k>/demo_native/<task>/episodes/, multi-task RoboTwin) are linked into DATA_DIR/demo_native.
"""
import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.settings import DEMO_SEED_BLOCK, DEMO_SEED_START, SETTINGS  # noqa: E402


def run(cmd, dry):
    print("+", cmd if isinstance(cmd, str) else shlex.join(cmd), flush=True)
    if not dry:
        subprocess.run(cmd, shell=isinstance(cmd, str), cwd=ROOT, check=True)


def link_native(out: Path, n_parts: int) -> None:
    """DATA_DIR/demo_native/<task>/episodes/seed<S>.hdf5 -> the episodes of every collection that has native ones."""
    srcs = [out / f"part{k}" / "demo_native" for k in range(n_parts)]
    if not any(d.is_dir() for d in srcs):
        return
    for d in srcs:
        for ep in sorted(d.glob("*/episodes/seed*.hdf5")):
            dst = out / "demo_native" / ep.parent.parent.name / "episodes" / ep.name
            if dst.is_symlink() or dst.exists():
                sys.exit(f"{dst}: two collections hold this scene; give the collections different seeds")
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.symlink_to(ep.resolve())
    print(f"+ linked the native episodes of {n_parts} collections -> {out / 'demo_native'}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--setting", required=True, choices=sorted(SETTINGS))
    p.add_argument("--out", required=True, help="data directory")
    p.add_argument("--program", help="privileged code folder (default privileged_code/<setting>/final)")
    p.add_argument("--n", type=int, help="scenes to collect")
    p.add_argument("--noise", type=float, help="noise injection sigma")
    p.add_argument("--push", action="append", default=None, metavar="SPEC", help="state disturbances STEP:hand|object:MM[:DIR[:STEPS]]")
    p.add_argument("--push-share", type=float, default=None, help="share of episodes pushed")
    p.add_argument("--seed-start", type=int, default=None,
                   help=f"first scene seed (default: each collection's seed_start, else {DEMO_SEED_START:,} + k * 50,000)")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--dry-run", action="store_true", help="print the commands only")
    a = p.parse_args()
    s = SETTINGS[a.setting]
    program = Path(a.program or ROOT / "privileged_code" / a.setting / "final").resolve()
    out = Path(a.out).resolve()
    if not program.is_dir():
        sys.exit(f"{program}: no such privileged code folder; name one with --program")
    if not a.dry_run:
        out.mkdir(parents=True, exist_ok=True)
    parts = s["parts"]
    if a.n is not None or a.noise is not None or a.push is not None:
        base = parts[0] if parts else {}
        parts = [dict(n=a.n or base.get("n", 100), noise=a.noise if a.noise is not None else base.get("noise", 0.0),
                      push=a.push if a.push is not None else base.get("push", []),
                      push_share=a.push_share if a.push_share is not None else base.get("push_share", 1.0),
                      **({"program": base["program"]} if base.get("program") else {}))]
    if not parts:
        sys.exit(f"{a.setting}: no default collection; give --n (see benchmarks/{s['bench']}/README.md)")
    single = len(parts) == 1 and not parts[0].get("take")
    files = []
    for k, part in enumerate(parts):
        f = out / "demo.hdf5" if single else out / f"part{k}" / "demo.hdf5"
        if not a.dry_run:
            f.parent.mkdir(parents=True, exist_ok=True)
        # a setting whose code has several versions or tasks keeps them in subfolders of the code folder
        prog = program / part["program"] if part.get("program") and (program / part["program"]).is_dir() else program
        if a.seed_start is not None:
            seed = a.seed_start + k * DEMO_SEED_BLOCK
        else:
            seed = part.get("seed_start", DEMO_SEED_START + k * DEMO_SEED_BLOCK)
        cmd = [sys.executable, "-m", f"benchmarks.{s['bench']}.collect", part.get("task", s["task"]), str(prog),
               str(part["n"]), str(f),
               "--seed-start", str(seed), "--workers", str(a.workers),
               "--action-noise", str(part.get("noise", 0.0))]
        for key in ("tasks", "keep_tasks"):   # a subset of the code folder's tasks (benchmark collect.py --tasks)
            if part.get(key):
                cmd += [f"--{key.replace('_', '-')}", ",".join(map(str, part[key]))]
        for spec in part.get("push") or []:
            cmd += ["--perturb", spec]
        if part.get("push"):
            cmd += ["--perturb-share", str(part.get("push_share", 1.0))]
        run(cmd + list(s.get("collect_flags", [])), a.dry_run)
        files.append(f"{f}:{part['take']}" if part.get("take") else str(f))
    if not single:
        print(f"+ mix {out / 'demo.hdf5'} {' '.join(files)}", flush=True)
        if not a.dry_run:
            from scripts.mix import mix
            mix(str(out / "demo.hdf5"), files)
            link_native(out, len(parts))
    for step in s.get("prepare", []):
        run(step.format(py=shlex.quote(sys.executable), lerobot_py=shlex.quote(os.environ.get("LEROBOT_PYTHON", sys.executable)),
                        d=shlex.quote(str(out)), task=s["task"], workers=a.workers), a.dry_run)
    print(f"training input: {out / s['train_input']}")


if __name__ == "__main__":
    main()
