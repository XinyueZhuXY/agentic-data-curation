#!/usr/bin/env python3
"""Prepare the failure analysis of the initial policy before (or while) the agent starts.

    initial_failure_analysis.py WORKSPACE [--eval initial_dev] [--n 100] [--poll 120]

1. evaluates the initial policy (`initial_s101`, last checkpoint) on the first N development scenes
   (`tools/fx eval`; free), unless that evaluation already exists;
2. waits until it is done;
3. runs `tools/fx failure-analysis initial --data initial --eval EVAL`, which writes
   results/failure_analysis/initial/FAILURE_ANALYSIS.md (the prompt's "Where you start" points there).
Run it in the background when the run is launched; it uses the workspace's own tools/fx.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


def fx(ws: Path, *args: str) -> str:
    p = subprocess.run([str(ws / "tools" / "fx"), *args], cwd=ws, capture_output=True, text=True)
    return p.stdout + p.stderr


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ws")
    ap.add_argument("--eval", default="initial_dev")
    ap.add_argument("--run", default="initial_s101")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--poll", type=int, default=120)
    a = ap.parse_args()
    ws = Path(a.ws).resolve()
    if (ws / "results" / "failure_analysis" / "initial" / "FAILURE_ANALYSIS.md").exists():
        print("already there")
        return

    def eval_job():
        try:
            st = json.loads(fx(ws, "status", "--json"))
        except ValueError:
            return None
        jobs = [j for j in st.get("jobs", []) if j.get("type") == "eval" and j.get("args", {}).get("name") == a.eval]
        return jobs[-1] if jobs else None

    if eval_job() is None:
        print(fx(ws, "eval", a.eval, a.run, "last", "--n", str(a.n)))
    while True:
        j = eval_job()
        if j and j.get("status") == "done":
            break
        if j and j.get("status") in ("failed", "killed"):
            sys.exit(f"evaluation {a.eval} {j.get('status')}")
        time.sleep(a.poll)
    print(fx(ws, "failure-analysis", "initial", "--data", "initial", "--eval", a.eval))


if __name__ == "__main__":
    main()
