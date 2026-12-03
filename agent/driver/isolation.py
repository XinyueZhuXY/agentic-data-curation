#!/usr/bin/env python3
"""Keep an agent inside its workspace: write <ws>/.claude/settings.json with deny rules for everything else.

    isolation.py WORKSPACE [--allow PATH ...]

Claude Code deny rules beat allow rules, so "only this folder" is written as "everything else": for every folder on the path from / to the workspace (and to the
agent's /tmp scratch, and any --allow path), every other existing child is denied for Read, Grep, Glob, Edit and
Write. The rules also forbid editing .claude/ and tools/. Rules name what exists when written: re-run before a
launch. Shell commands are not file tools: guard_bash.py refuses them before they run (a PreToolUse hook)
and audit.py re-checks every turn afterwards.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

TOOLS = ("Read", "Grep", "Glob", "Edit", "Write")


def scratch_dir(workspace: Path) -> Path:
    slug = str(workspace).replace("/", "-").replace("_", "-")
    return Path(f"/tmp/claude-{os.getuid()}") / slug


def outside(allowed: list[Path]) -> list[Path]:
    keep: set[Path] = set()
    for path in allowed:
        keep.add(path)
        keep.update(path.parents)
    denied: set[Path] = set()
    for path in allowed:
        for ancestor in reversed(path.parents):
            try:
                children = list(ancestor.iterdir())
            except OSError:
                continue
            for child in children:
                if child not in keep and not any(child == a or child in a.parents for a in allowed):
                    denied.add(child)
    return sorted(denied)


def rule(tool: str, path: Path) -> str:
    try:
        is_dir = path.is_dir() and not path.is_symlink()
    except OSError:
        is_dir = False
    return f"{tool}(/{path}{'/**' if is_dir else ''})"


def write_settings(workspace: Path, extra: list[Path] = ()) -> int:
    workspace = Path(os.path.abspath(workspace))
    allowed = [workspace, scratch_dir(workspace), Path("/tmp")] + [Path(os.path.abspath(p)) for p in extra]
    resolved = Path(os.path.realpath(workspace))
    if resolved != workspace:
        allowed.append(resolved)
    rules = [rule(t, p) for p in outside(allowed) for t in TOOLS]
    rules += [f"{t}(/{workspace}/{d}/**)" for t in ("Edit", "Write") for d in (".claude", "tools")]
    # other agents' claude scratch folders under /tmp
    tmp_claude = Path(f"/tmp/claude-{os.getuid()}")
    if tmp_claude.exists():
        for child in tmp_claude.iterdir():
            if child != scratch_dir(workspace):
                rules += [rule(t, child) for t in TOOLS]
    target = workspace / ".claude" / "settings.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    guard = Path(__file__).resolve().parent / "guard_bash.py"   # shell commands: refused before they run
    hooks = {"PreToolUse": [{"matcher": "Bash", "hooks": [
        {"type": "command", "command": f"python3 {guard} {workspace}"}]}]}
    target.write_text(json.dumps({"permissions": {"deny": sorted(set(rules))}, "hooks": hooks}, indent=1) + "\n")
    return len(rules)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("workspace"); p.add_argument("--allow", action="append", default=[])
    a = p.parse_args()
    print(f"{write_settings(Path(a.workspace), [Path(x) for x in a.allow])} deny rules -> {a.workspace}/.claude/settings.json")
