#!/usr/bin/env python3
"""Train a setting's policy with its fixed recipe.

    python scripts/train.py --setting ID --data DATA_DIR|PATH --out RUN_DIR [--steps N] [--seed K] [--opt key=value ...]

--data is the directory written by scripts/collect.py (its training input is used) or a training input itself
(e.g. the released data set). --steps and --seed default to the setting's final run (scripts/settings.py).
"""
import argparse
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.settings import SETTINGS, policy_python  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--setting", required=True, choices=sorted(SETTINGS))
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int)
    p.add_argument("--seed", type=int)
    p.add_argument("--opt", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--final-only", action="store_true",
                   help="keep only the final checkpoint (LeRobot policies; default: ten checkpoints per training)")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    s = SETTINGS[a.setting]
    data = Path(a.data).resolve()
    if (data / s["train_input"]).exists():
        data = data / s["train_input"]
    cmd = [policy_python(s), "-m", "policies.train", "--policy", s["policy"], "--data", str(data), "--out",
           str(Path(a.out).resolve()), "--steps", str(a.steps or s["steps"]), "--seed",
           str(a.seed if a.seed is not None else s["seed"])]
    opts = list(s.get("opts", [])) + a.opt
    if a.final_only and s["policy"] in ("dp", "smolvla"):
        opts.append(f"_save_freq={a.steps or s['steps']}")
    if opts:
        cmd += ["--opt", *opts]
    print("+", shlex.join(cmd), flush=True)
    if not a.dry_run:
        sys.exit(subprocess.call(cmd, cwd=ROOT))


if __name__ == "__main__":
    main()
