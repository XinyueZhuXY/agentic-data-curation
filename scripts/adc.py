#!/usr/bin/env python3
"""Agentic Data Curation on one task, from writing the initial privileged code to the improvement run.

    python scripts/adc.py status  --setting ID [--work DIR]            # where the task stands and the next command
    python scripts/adc.py run     --setting ID --gpus 0 [--work DIR]   # step 1 then step 2, one after the other
    python scripts/adc.py write   --setting ID [--work DIR] [write_initial_code.py options]
    python scripts/adc.py improve --setting ID --gpus 0 [--work DIR] [improve.py options]

Step 1 (write) runs scripts/write_initial_code.py into WORK/<setting>/initial: a coding agent writes the GaP program
and runs it once on the held-out scenes (WORK/<setting>/initial/final.json).
Step 2 (improve) starts only when that program succeeds on at least 97% of the held-out scenes. It puts the program
in WORK/<setting>/initial_code (with the setting's released gap_program.json, if any, and a README with the result)
and runs scripts/improve.py --initial-program WORK/<setting>/initial_code --make-initial: the initial demonstrations,
the initial policy and the improvement agent. privileged_code/ is not changed.

`status` reads only files and prints the next command, so an agent can call it at any time to decide what to do.
Options after the known ones go to the underlying script (e.g. --dry-run, --agent stub, --initial-n 200).
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from write_initial_code import ELSEWHERE, TASKS  # noqa: E402

ACCEPT = 0.97


def paths(work: Path, setting: str) -> dict[str, Path]:
    base = work / setting
    return {"base": base, "initial": base / "initial", "final": base / "initial" / "final.json",
            "workflow": base / "initial" / "workflow", "code": base / "initial_code", "runs": base / "improve"}


def held_out(p: dict[str, Path]) -> tuple[float, int, int] | None:
    if not p["final"].exists():
        return None
    d = json.load(open(p["final"]))
    return float(d["success_rate"]), int(d.get("num_success", 0)), int(d.get("episodes", 0))


def check_setting(setting: str) -> None:
    if setting in ELSEWHERE:
        raise SystemExit(f"{setting}: its initial code is written in RoboSimStudio's GaP harness, not here")
    if "{k}" in TASKS[setting][0]:
        raise SystemExit(f"{setting} is multi-task: write each task with scripts/write_initial_code.py --task-index K, "
                         "then run scripts/improve.py (docs/new_tasks.md)")


def status(a, extra) -> int:
    p = paths(a.work, a.setting)
    me = f"{sys.executable} scripts/adc.py"
    res = held_out(p)
    if not p["initial"].exists():
        print(f"step 1 not started: no {p['initial']}")
        print(f"next: {me} run --setting {a.setting} --gpus <id> --work {a.work}")
        return 0
    if res is None:
        print(f"step 1 in progress or stopped: {p['initial']} has no final.json yet "
              f"(transcript {p['initial'] / 'agent.jsonl'})")
        print("next: wait while the authoring agent runs; if it has ended, rerun step 1 in a new --work folder")
        return 0
    rate, k, n = res
    print(f"step 1 done: the initial privileged code succeeds on {k}/{n} held-out scenes ({100 * rate:.1f}%)")
    if rate < ACCEPT:
        print(f"below {100 * ACCEPT:.0f}%: step 2 will not start. next: rerun step 1 in a new --work folder")
        return 0
    runs = sorted(p["runs"].glob("workspaces/*")) if p["runs"].exists() else []
    if not runs:
        print(f"next: {me} improve --setting {a.setting} --gpus <id> --work {a.work}")
        return 0
    for ws in runs:
        state = (ws / "STATE").read_text().strip() if (ws / "STATE").exists() else "?"
        print(f"step 2 run {ws.name}: STATE {state}; results in {ws / 'results'}")
    print("next: wait; the improvement agent works on its own. Stop it with: echo DONE > <workspace>/STATE")
    return 0


def write(a, extra) -> int:
    check_setting(a.setting)
    p = paths(a.work, a.setting)
    if p["initial"].exists():
        raise SystemExit(f"{p['initial']} exists: step 1 was started already (see: scripts/adc.py status)")
    if "--dry-run" not in extra:
        p["base"].mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(ROOT / "scripts" / "write_initial_code.py"), "--setting", a.setting,
           "--out", str(p["initial"])]
    if "--profile" not in extra:
        cmd += ["--profile", TASKS[a.setting][1]]   # the profile the released initial code was written under
    print("+ " + " ".join(cmd + extra), flush=True)
    code = subprocess.call(cmd + extra, cwd=ROOT)
    res = held_out(p)
    if res:
        print(f"step 1: {res[1]}/{res[2]} held-out scenes ({100 * res[0]:.1f}%)")
    return code


def improve(a, extra) -> int:
    check_setting(a.setting)
    p = paths(a.work, a.setting)
    dry = "--dry-run" in extra
    res = held_out(p)
    if res is None and not dry:
        raise SystemExit(f"no {p['final']}: finish step 1 first (scripts/adc.py status)")
    if res and res[0] < ACCEPT and not dry:
        raise SystemExit(f"the initial code succeeds on {100 * res[0]:.1f}% of the held-out scenes, below "
                         f"{100 * ACCEPT:.0f}%: step 2 does not start")
    if not dry:
        if p["code"].exists():
            shutil.rmtree(p["code"])
        p["code"].mkdir(parents=True)
        shutil.copytree(p["workflow"], p["code"] / "workflow")
        released = ROOT / "privileged_code" / a.setting / "initial" / "gap_program.json"
        if released.exists():
            shutil.copy(released, p["code"] / "gap_program.json")
        (p["code"] / "README.md").write_text(
            f"# Initial privileged code for {a.setting}\n\nWritten by scripts/write_initial_code.py. It succeeds on "
            f"{res[1]}/{res[2]} held-out scenes ({100 * res[0]:.1f}%).\n")
    cmd = [sys.executable, str(ROOT / "scripts" / "improve.py"), "--setting", a.setting, "--gpus", a.gpus,
           "--work", str(p["runs"]), "--initial-program", str(p["code"]), "--make-initial"]
    print("+ " + " ".join(cmd + extra), flush=True)
    if dry and not p["code"].exists():
        print(f"(dry run: {p['code']} is made from step 1's program, so improve.py's own dry run is skipped)")
        return 0
    return subprocess.call(cmd + extra, cwd=ROOT)


def run(a, extra) -> int:
    if "--dry-run" in extra:
        write(a, ["--dry-run"])
        return improve(a, extra)
    code = write(a, [])
    if code != 0:
        print(f"step 1 ended with exit {code}")
    return improve(a, extra)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("status", "run", "write", "improve"))
    p.add_argument("--setting", required=True, choices=sorted(set(TASKS) | ELSEWHERE))
    p.add_argument("--work", type=Path, default=ROOT / "work" / "adc", help="default: work/adc")
    p.add_argument("--gpus", default="0", help="GPUs for step 2 (default 0)")
    a, extra = p.parse_known_args()
    a.work = a.work.resolve()
    return {"status": status, "run": run, "write": write, "improve": improve}[a.command](a, extra)


if __name__ == "__main__":
    sys.exit(main())
