#!/usr/bin/env python3
"""Evaluate released checkpoints on the held-out scenes and compare with the paper's numbers.

    python scripts/reproduce_checkpoints.py --setting ID [--column COLUMN ...] --downloads DIR --out DIR
        [--gpu 0] [--workers 4] [--python PY] [--dry-run]

For each released column of the setting (evaluation/results/manifest.json; DIR holds scripts/download.py's output, DIR/<setting>/
<column>/), runs scripts/eval.py --split heldout with that column's protocol (actions per chunk, checkpoint,
held-out scene file) and appends one JSON line to OUT/reproduction.jsonl: setting, column, paper number, reproduced
successes / n, the difference and a 95% Wilson interval of the reproduced rate, and whether the paper number lies in
it. Waits for the GPU to be free of other processes before each evaluation.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COLUMNS = ("benchmark_data", "initial_code", "final_code")
PAPER_KEY = {"benchmark_data": "benchmark_data", "initial_code": "initial_code_data",
             "final_code": "final_code_data"}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def paper_number(results: dict, column: str):
    """The paper's number of a column (multi-task settings: the mean over their tasks)."""
    key = PAPER_KEY[column]
    return results.get(key, results.get("mean", {}).get(key) if isinstance(results.get("mean"), dict) else None)


def gpu_busy(gpu: int) -> bool:
    q = subprocess.run(["nvidia-smi", "-i", str(gpu), "--query-compute-apps=pid", "--format=csv,noheader"],
                       capture_output=True, text=True).stdout.strip()
    return bool(q)


def table(files: list[str]) -> str:
    """docs/reproduction.md rows from reproduction.jsonl files (the last row per setting and column wins)."""
    man = {s["setting"]: s for s in json.loads((ROOT / "evaluation" / "results" / "manifest.json").read_text())["settings"]}
    rows = {}
    for f in files:
        for line in open(f):
            r = json.loads(line)
            if r.get("n"):
                rows[(r["setting"], r["column"])] = r
    out = ["| Setting | Column | Paper | Reproduced | 95% interval | Within interval |", "|---|---|---:|---:|---|---|"]
    order = list(man)
    for (s, c), r in sorted(rows.items(), key=lambda kv: (order.index(kv[0][0]), COLUMNS.index(kv[0][1]))):
        paper = paper_number(man[s]["results"], c)
        lo, hi = wilson(r["successes"], r["n"])
        ok = paper is not None and 100 * lo <= paper <= 100 * hi
        out.append(f"| `{s}` | {c.replace('_', ' ')} | {paper} | {r['successes']}/{r['n']} = {r['reproduced']} | "
                   f"{100 * lo:.1f}-{100 * hi:.1f} | {'yes' if ok else 'no'} |")
    return "\n".join(out)


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "--table":
        print(table(sys.argv[2:]))
        return 0
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--setting", required=True)
    p.add_argument("--column", nargs="*", choices=COLUMNS)
    p.add_argument("--downloads", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--not-after", help="UTC time HH:MM after which no new evaluation starts (GPU reserved later)")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    man = {s["setting"]: s for s in json.loads((ROOT / "evaluation" / "results" / "manifest.json").read_text())["settings"]}
    if a.setting not in man:
        raise SystemExit(f"{a.setting}: no released checkpoints")
    man = man[a.setting]
    cols = a.column or [c for c in COLUMNS if (a.downloads / a.setting / c).is_dir()]
    a.out.mkdir(parents=True, exist_ok=True)
    for col in cols:
        run = a.downloads / a.setting / col
        res = a.out / f"{a.setting}.{col}.json"
        cmd = [a.python, str(ROOT / "scripts" / "eval.py"), "--setting", a.setting, "--column", col, "--run", str(run),
               "--split", "heldout", "--workers", str(a.workers), "--out", str(res)]
        print("+", shlex.join(cmd), flush=True)
        if a.dry_run:
            continue
        while gpu_busy(a.gpu):
            time.sleep(60)
        if a.not_after and time.strftime("%H:%M", time.gmtime()) >= a.not_after:
            print(f"skipped {col}: past {a.not_after} UTC", flush=True)
            with open(a.out / "reproduction.jsonl", "a") as f:
                f.write(json.dumps({"setting": a.setting, "column": col, "skipped": f"past {a.not_after} UTC"}) + "\n")
            continue
        t0 = time.time()
        proc = subprocess.run(cmd, cwd=ROOT, env={**__import__("os").environ, "CUDA_VISIBLE_DEVICES": str(a.gpu)},
                              capture_output=True, text=True)
        (a.out / f"{a.setting}.{col}.log").write_text(proc.stdout + proc.stderr)
        row = {"setting": a.setting, "column": col, "paper": paper_number(man["results"], col),
               "command": shlex.join(cmd[1:]), "exit": proc.returncode, "hours": round((time.time() - t0) / 3600, 2)}
        if proc.returncode == 0 and res.exists():
            r = json.loads(res.read_text())
            k, n = int(r.get("successes", 0)), int(r.get("n", 0))
            lo, hi = wilson(k, n)
            row.update(successes=k, n=n, reproduced=round(100 * k / n, 1) if n else None, ci95=[round(100 * lo, 1),
                       round(100 * hi, 1)])
            if row["paper"] is not None and n:
                row["difference"] = round(row["reproduced"] - row["paper"], 1)
                row["paper_in_ci"] = 100 * lo <= row["paper"] <= 100 * hi
        else:
            row["error"] = (proc.stdout + proc.stderr).strip()[-400:]
        with open(a.out / "reproduction.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
