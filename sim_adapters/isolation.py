"""Keep an agent inside its workspace: write `<ws>/.claude/settings.json`.

The workspace holds everything the agent needs; the simulator, the harness and GaP are
run through its helper scripts, never read. So the rule is simply "nothing outside the
workspace". Claude Code deny rules beat allow rules, so "only this folder" is written as
"everything else": for every folder on the path from `/` to the workspace (and to the
agent's own `/tmp` scratch), every other child is denied. Nothing is kept in a hand-made
list, so other workspaces, solvers, shipped graphs, ledgers, hidden noise draws and old
session transcripts are all covered.

The rules name what exists when they are written; run `python -m sim_adapters.runner --relock
ROOT` before launching agents to cover anything created since.

Deny rules govern Claude Code's file tools (Read, Grep, Glob, Edit, Write). A shell
command is not a file tool; the prompt states the same boundary for those.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

TOOLS = ("Read", "Grep", "Glob", "Edit", "Write")


def scratch_dir(workspace: Path) -> Path:
    """Where Claude Code puts a session's scratch files for a session started in `workspace`."""
    slug = str(workspace).replace("/", "-").replace("_", "-")
    return Path(f"/tmp/claude-{os.getuid()}") / slug


def _outside(allowed: list[Path]) -> list[Path]:
    """Every existing path that is neither an allowed path, inside one, nor on the way to one."""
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


def _rule(tool: str, path: Path) -> str:
    # Claude Code permission paths: `//abs/path` is absolute; `/**` covers a whole folder.
    suffix = "/**" if path.is_dir() and not path.is_symlink() else ""
    return f"{tool}(/{path}{suffix})"


def deny_rules(workspace: Path) -> list[str]:
    workspace = Path(os.path.abspath(workspace))
    allowed = [workspace, scratch_dir(workspace)]
    resolved = Path(os.path.realpath(workspace))
    if resolved != workspace:
        allowed.append(resolved)
    rules = [_rule(tool, path) for path in _outside(allowed) for tool in TOOLS]
    # The rules themselves are not the agent's to change.
    rules += [f"{tool}(/{workspace}/.claude/**)" for tool in ("Edit", "Write")]
    return rules


def write_settings(workspace: Path) -> int:
    settings = {"permissions": {"deny": deny_rules(workspace)}}
    target = workspace / ".claude" / "settings.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(settings, indent=1) + "\n")
    return len(settings["permissions"]["deny"])


def built_here(workspace: Path) -> bool:
    try:
        manifest = json.loads((workspace / "manifest.json").read_text())
    except (OSError, ValueError):
        return False
    return manifest.get("builder") in ("sim_adapters", "self-learning")


def relock(root: Path) -> list[tuple[Path, int]]:
    """Rewrite the rules of every workspace under `root` that this pipeline built.

    Workspaces made by older tooling keep the settings they were given.
    """
    return [(ws, write_settings(ws)) for ws in sorted(root.iterdir())
            if ws.is_dir() and built_here(ws)]
