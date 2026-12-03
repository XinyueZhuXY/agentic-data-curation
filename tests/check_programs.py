#!/usr/bin/env python3
"""Static check of all released privileged code (GaP programs) against the installed GaP runtime (no simulator needed).

    python tests/check_programs.py [--registries DIR ...]

Per program (privileged_code/*/{initial,final}/**/workflow/workflow.json): parse it with GaP's loader, run GaP's
validator (node and edge contracts, script signatures, reachability), and resolve its task file in sim_adapters/tasks/.
Scripted privileged code (program.py) is compiled. Prints one line per program and exits non-zero on
any error.
"""
import argparse
import json
import py_compile
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--registries", nargs="*", default=[], help="GaP skill registries (optional)")
    a = p.parse_args()
    from gap.runtime.validate import validate_workflow
    from gap.runtime.workflow import load_workflow
    from sim_adapters.spec import task_path
    registry = None
    if a.registries:
        from gap.skills import load_registry_set, resolve_registries
        registry = load_registry_set(resolve_registries([Path(r) for r in a.registries]))
    bad = 0
    for wf in sorted(ROOT.glob("privileged_code/*/*/**/workflow/workflow.json")):
        prog = wf.parent.parent
        name = str(prog.relative_to(ROOT / "privileged_code"))
        try:
            issues = validate_workflow(load_workflow(wf), skill_registry=registry)
            errors = [i for i in issues if i.severity == "error"]
            cfg = prog / "gap_program.json"
            task = (json.loads(cfg.read_text()).get("self_learning") or {}).get("task") if cfg.exists() else None
            if task and not task_path(task).exists() and not (prog / task).exists():
                errors.append(f"task file {task} not found")
        except Exception as e:  # noqa: BLE001
            errors = [f"{type(e).__name__}: {e}"]
        bad += bool(errors)
        print(f"{'FAIL' if errors else 'ok  '} graph   {name}" + (f"  {errors[:3]}" if errors else ""))
    for py in sorted(ROOT.glob("privileged_code/*/final/program.py")):
        try:
            py_compile.compile(str(py), doraise=True)
            print(f"ok   script  {py.parent.relative_to(ROOT / 'privileged_code')}")
        except py_compile.PyCompileError as e:
            bad += 1
            print(f"FAIL script  {py.parent.relative_to(ROOT / 'privileged_code')}  {e}")
    print(f"{bad} program(s) with errors")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
