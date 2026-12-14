#!/usr/bin/env python3
"""Check a benchmark installation: run released privileged code on fixed scenes and compare with stored references.

    python scripts/check_env.py --setting ID [--program initial|final] [--n 3] [--workers 1] [--keep DIR]
                                [--write-ref] [--dry-run]

Runs scripts/collect.py for the setting on the scenes from 3,000,000 on (no noise, no pushes), then compares with
evaluation/results/env_refs/<setting>.json, which was written on the machines the paper's runs used:

  success      which scenes the program solved, out of how many attempts (must match)
  trajectory   per kept demonstration: its length and a hash of its first 50 recorded actions rounded to 1e-3
               (should match; a mismatch with matching success usually means a different GPU, driver or BLAS build,
               which changes rendered images or contact solutions in the last digits)

Exit code 0 when success matches (trajectory differences are reported as warnings), 1 otherwise. --write-ref
stores the result as the new reference. Needs the setting's simulator environment (docs/install.md).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.settings import DEMO_SEED_START, SETTINGS  # noqa: E402

REFS = ROOT / "evaluation" / "results" / "env_refs"
HASH_STEPS = 50


def summarize(demo: Path, log: str) -> dict:
    import h5py
    import numpy as np
    m = re.findall(r"attempts (\d+) kept (\d+)", log)
    attempts, kept = (int(m[-1][0]), int(m[-1][1])) if m else (None, None)
    demos = []
    if demo.exists():
        with h5py.File(demo, "r") as f:
            g = f["data"]
            for name in sorted(g, key=lambda s: int(s.split("_")[-1])):
                d = g[name]
                act = np.round(np.asarray(d["actions"][:HASH_STEPS], dtype=np.float64), 3)
                seed = d.attrs.get("seed", None)
                demos.append({"seed": int(seed) if seed is not None else None, "length": int(d["actions"].shape[0]),
                              "actions_sha256": hashlib.sha256(np.ascontiguousarray(act).tobytes()).hexdigest()[:16]})
    return {"attempts": attempts, "kept": kept, "demos": demos}


def compare(got: dict, ref: dict) -> tuple[bool, list[str]]:
    notes, ok = [], True
    if (got["attempts"], got["kept"]) != (ref["attempts"], ref["kept"]):
        ok = False
        notes.append(f"success differs: attempts/kept {got['attempts']}/{got['kept']}, "
                     f"reference {ref['attempts']}/{ref['kept']}")
    gs, rs = [d["seed"] for d in got["demos"]], [d["seed"] for d in ref["demos"]]
    if gs != rs:
        ok = False
        notes.append(f"solved scenes differ: {gs}, reference {rs}")
    for g, r in zip(got["demos"], ref["demos"]):
        if g["length"] != r["length"] or g["actions_sha256"] != r["actions_sha256"]:
            notes.append(f"warning: scene {g['seed']}: length {g['length']} (reference {r['length']}), "
                         f"action hash {g['actions_sha256']} (reference {r['actions_sha256']})")
    return ok, notes


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--setting", required=True,   # the settings with released final code
                   choices=sorted(s for s in SETTINGS if (ROOT / "privileged_code" / s / "final").is_dir()))
    p.add_argument("--program", choices=("initial", "final"), default="final")
    p.add_argument("--n", type=int, default=3, help="successful episodes to collect")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--keep", help="keep the collected data here (default: a temporary folder)")
    p.add_argument("--write-ref", action="store_true", help="store the result as the reference")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    out = Path(a.keep).resolve() if a.keep else Path(tempfile.mkdtemp(prefix=f"check_env_{a.setting}_"))
    cmd = [sys.executable, str(ROOT / "scripts" / "collect.py"), "--setting", a.setting, "--out", str(out),
           "--program", str(ROOT / "privileged_code" / a.setting / a.program), "--n", str(a.n), "--noise", "0",
           "--seed-start", str(DEMO_SEED_START), "--workers", str(a.workers)]
    print("+", shlex.join(cmd), flush=True)
    if a.dry_run:
        return 0
    p_ = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    log = p_.stdout + p_.stderr
    if p_.returncode:
        print(log[-3000:])
        print(f"FAIL {a.setting}: the collection did not run (exit {p_.returncode})")
        return 1
    got = summarize(out / "demo.hdf5", log)
    got.update(setting=a.setting, program=a.program, n=a.n, seed_start=DEMO_SEED_START)
    ref_file = REFS / f"{a.setting}.json" if a.program == "final" else REFS / f"{a.setting}.{a.program}.json"
    if a.write_ref:
        REFS.mkdir(parents=True, exist_ok=True)
        ref_file.write_text(json.dumps(got, indent=1) + "\n")
        print(f"wrote reference {ref_file}: attempts {got['attempts']} kept {got['kept']}")
        return 0
    if not ref_file.exists():
        print(json.dumps(got, indent=1))
        print(f"no reference for {a.setting} ({ref_file.name}); the program ran: attempts {got['attempts']} "
              f"kept {got['kept']}")
        return 0 if got["kept"] else 1
    ok, notes = compare(got, json.loads(ref_file.read_text()))
    for n in notes:
        print("  " + n)
    print(f"{'PASS' if ok else 'FAIL'} {a.setting}: {got['kept']}/{got['attempts']} scenes solved"
          + ("" if ok else " (does not match the reference)"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
