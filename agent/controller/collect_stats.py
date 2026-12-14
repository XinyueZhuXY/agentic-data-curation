#!/usr/bin/env python3
"""Write <OUT stem>_stats.json for a collect / privileged code check whose adapter printed only its summary line
(docs/CONTRACT.md: "attempts A kept K"; code checks: "K/A succeeded"; "perturbed episodes completed P/Q").
An adapter that writes the stats file itself is left alone.

    collect_stats.py OUT.hdf5 LOG
"""
import json
import re
import sys
from pathlib import Path

out, log = Path(sys.argv[1]), Path(sys.argv[2])
stats = out.parent / f"{out.stem}_stats.json"
if stats.exists():
    sys.exit(0)
text = log.read_text(errors="ignore") if log.exists() else ""
s = {}
m = re.findall(r"attempts (\d+) kept (\d+)", text)
if m:
    att, kept = map(int, m[-1])
    s.update(attempts=att, successes=kept, num_demos=kept)
m = re.findall(r"(\d+)/(\d+) succeeded", text)
if m:
    ok, att = map(int, m[-1])
    s.update(attempts=att, successes=ok)
m = re.findall(r"perturbed episodes completed (\d+)/(\d+)", text)
if m:
    pok, pn = map(int, m[-1])
    if pn:
        s.update(perturbed_attempts=pn, perturbed_successes=pok)
m = re.findall(r"^summary: (.+)$", text, flags=re.M)   # what the benchmark reports beside the success
if m:
    s["summary"] = m[-1]
for line in reversed(text.splitlines()):   # a JSON summary line {"n": A, "successes": K, "failures": {...}}
    line = line.strip()
    if line.startswith("{") and '"successes"' in line and "attempts" not in s:
        try:
            j = json.loads(line)
            s.update(attempts=int(j["n"]), successes=int(j["successes"]), failure_counts=j.get("failures"))
        except (ValueError, KeyError):
            pass
        break
if "attempts" in s:
    s["success_rate"] = s["successes"] / max(1, s["attempts"])
if out.exists() and "num_demos" in s:
    try:
        import h5py
        with h5py.File(out, "r") as f:
            s["num_demos"] = len(f["data"])
            s["num_frames"] = int(sum(f["data"][k]["actions"].shape[0] for k in f["data"]))
    except Exception:  # noqa: BLE001
        pass
stats.write_text(json.dumps(s, indent=1) + "\n")
print(json.dumps(s))
