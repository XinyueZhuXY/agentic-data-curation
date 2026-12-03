#!/usr/bin/env python3
"""PreToolUse hook for agent runs: refuse a shell command before it runs if it reaches outside the run.

Installed by isolation.py into <ws>/.claude/settings.json for the Bash tool. Claude Code passes the tool call
as JSON on stdin; exit 2 blocks the call and shows stderr to the agent.

Allowed absolute paths: the workspace, /tmp, the session's own stored tool results, the interpreters named in
<ws>/tools/fx.json (analysis_python, local_python: their environments) and its "allowed_paths" (e.g. simulator
library sources those interpreters import). Blocked: any other path under /home, /data, /mnt, /srv, /opt, /root;
~ and $HOME; direct ssh/scp/rsync or the GPU machine's name (compute goes through tools/fx). audit.py re-checks
every turn afterwards with the same rules.
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

TRANSFER = r"\b(ssh|scp|rsync|sftp)\b"
ABS = re.compile(r"(?<![\w.~-])(/(?:home|data|mnt|srv|opt|root)(?:/[^\s'\"`;|&)<>]*)?)")
HOME = re.compile(r"(?<![\w/])~(?:/|\s|$)|\$HOME|\$\{HOME\}")


def fx_cfg(ws: str) -> dict:
    try:
        return json.loads((Path(ws) / "tools" / "fx.json").read_text())
    except (OSError, ValueError):
        return {}


def hosts(ws: str) -> re.Pattern:
    host = fx_cfg(ws).get("ssh") or ""
    return re.compile(TRANSFER + (f"|{re.escape(host)}" if host else ""))


def allowed_prefixes(ws: str) -> list[str]:
    out = [ws.rstrip("/") + "/", ws.rstrip("/")]
    c = fx_cfg(ws)
    for key in ("analysis_python", "local_python"):
        py = c.get(key) or ""
        if py:
            out.append(str(Path(py).parent.parent) + "/")   # the venv
            out.append(py)
    slug = ws.replace("/", "-").replace("_", "-")
    out.append(f"{Path.home()}/.claude/projects/{slug}/")
    return out + [str(p).rstrip("/") + "/" for p in c.get("allowed_paths") or []]


CD = re.compile(r"(?:^|[;&|(\s])cd\s+([^\s;&|)]+)")
DOTS = re.compile(r"(?<![\w/.-])((?:[\w.-]+/)*\.\.(?:/[^\s'\"`;|&)<>]*)?)")


def escapes(command: str, ws: str, cwd: str) -> str | None:
    """A relative path with .. that resolves outside the workspace (and /tmp), following cd's in the command."""
    events = sorted([(m.start(), "cd", m.group(1)) for m in CD.finditer(command)]
                    + [(m.start(), "rel", m.group(1)) for m in DOTS.finditer(command)])
    here = cwd or ws
    for _, kind, tok in events:
        tok = tok.strip("'\"")
        target = os.path.normpath(tok if tok.startswith("/") else os.path.join(here, tok))
        if kind == "cd":
            if not tok.startswith(("~", "$")):
                here = target
            continue
        if not (target == ws or target.startswith(ws + "/") or target.startswith("/tmp")):
            return f"{tok} (= {target})"
    return None


def check(command: str, ws: str, cwd: str = "") -> str | None:
    own = command.replace(ws, "")
    machine = hosts(ws).search(own)
    if machine and not re.search(r"(^|[\s;&|(])(\./)?tools/fx\b", command):
        return f"direct machine access ({machine.group(0)}): use tools/fx"
    if HOME.search(command):
        return "~ / $HOME are outside the workspace: use paths inside the workspace"
    esc = escapes(command, ws, cwd)
    if esc:
        return f"{esc} is outside this run's workspace"
    ok = allowed_prefixes(ws)
    for m in ABS.finditer(command):
        p = m.group(1)
        if any(p == a.rstrip("/") or p.startswith(a) for a in ok):
            continue
        return f"{p} is outside this run's workspace"
    return None


def main() -> None:
    try:
        ev = json.load(sys.stdin)
    except ValueError:
        sys.exit(0)
    if ev.get("tool_name") != "Bash":
        sys.exit(0)
    cmd = (ev.get("tool_input") or {}).get("command") or ""
    ws = sys.argv[1] if len(sys.argv) > 1 else ev.get("cwd", "")
    why = check(cmd, str(Path(ws).resolve()), ev.get("cwd", ""))
    if why:
        print(f"Blocked: {why}. This run may use only its workspace, /tmp and the tools in tools/.", file=sys.stderr)
        sys.exit(2)
    sys.exit(0)


if __name__ == "__main__":
    main()
