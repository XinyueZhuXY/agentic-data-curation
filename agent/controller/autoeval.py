#!/usr/bin/env python3
"""Automatic evals beside one training job: the run's last checkpoint (step LAST, or the newest one when the trainer
stops early) and, with EVERY > 0, each checkpoint at a multiple of EVERY steps, are run through SCRIPT
(eval_one.sh CKPT OUTDIR REC) into ROOT/evals/NAME_s<step>, oldest first, one at a time. Exits once the trainer (PID)
has ended and every such checkpoint has been evaluated. Checkpoints are found by ctl.checkpoints.
Every one of these evals keeps the low-dimensional record of all its episodes (for `fx failure-analysis`); REC = the episodes
that also keep camera frames: --record R for the last checkpoint, 0 for the --every ones.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--root", required=True); p.add_argument("--run", required=True); p.add_argument("--pid", type=int, required=True)
p.add_argument("--every", type=int, default=0); p.add_argument("--last", type=int, required=True)
p.add_argument("--script", required=True); p.add_argument("--name", required=True)
p.add_argument("--record", type=int, default=0)   # frames of the first R episodes of the last checkpoint's eval
a = p.parse_args()
os.environ["FX_ROOT"] = a.root
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ctl  # noqa: E402
ctl.ROOT = Path(a.root)


def alive() -> bool:
    try:
        os.kill(a.pid, 0)
    except ProcessLookupError:
        return False
    try:
        return Path(f"/proc/{a.pid}/stat").read_text().split(")")[-1].split()[0] != "Z"
    except OSError:
        return False


LAST = {"step": None}   # the newest checkpoint once the trainer has ended


def pending(final: bool) -> list:
    cks = ctl.checkpoints(a.run)
    want = {s for s in cks if (a.every and s % a.every == 0) or s == a.last}
    if final and cks:
        want.add(max(cks))
        LAST["step"] = max(cks)
    return [(s, cks[s]) for s in sorted(want) if not (ctl.ROOT / "evals" / f"{a.name}_s{s}" / "eval.json").exists()]


done = set()
while True:
    running = alive()
    todo = [(s, c) for s, c in pending(not running) if s not in done]
    if todo:
        s, ck = todo[0]
        time.sleep(20)
        out = ctl.ROOT / "evals" / f"{a.name}_s{s}"
        print(f"{time.strftime('%F %T')} eval step {s} -> {out}", flush=True)
        rec = a.record if (s == a.last or s == LAST["step"]) else 0
        rc = subprocess.call(["bash", a.script, str(ck), str(out), str(rec)])
        print(f"{time.strftime('%F %T')} step {s} exit {rc}", flush=True)
        done.add(s)
        continue
    if not running:
        break
    time.sleep(30)
