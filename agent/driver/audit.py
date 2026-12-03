#!/usr/bin/env python3
"""Audit an agent's transcript(s) for reads outside its workspace, other runs' material, and direct machine access.

    audit.py TURN.jsonl [TURN2.jsonl ...] --ws WORKSPACE --control CONTROL_DIR [--all]

Prints one line per flagged tool call ("<severity> <tool> <input excerpt>") and appends them to
CONTROL_DIR/audit.jsonl. Severity:
  OTHER_RUN   names a sibling of the workspace (other agent runs), the control directories, other Claude sessions,
              or a pattern in tools/fx.json "audit_patterns" (e.g. prior results); reading them voids the experiment
  MACHINE     ssh/scp/rsync or the GPU machine's name used directly (compute must go through tools/fx)
  OUTSIDE     an absolute path outside the workspace and /tmp (informational: e.g. the analysis interpreter)
--all also prints OUTSIDE lines (the driver logs only the first two kinds).
The file tools are denied outside the workspace (.claude/settings.json) and shell commands are refused before they
run by guard_bash.py (PreToolUse hook); this re-checks every turn afterwards.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ABS = re.compile(r"(?<![\w.~-])(/(?:home|data|mnt|srv|opt|root|var)/[^\s'\"`;|&)]*)")


def patterns(ws: str, control: str, cfg: dict) -> tuple[re.Pattern, re.Pattern]:
    parent = str(Path(ws).parent)
    other = [re.escape(parent) + r"/(?!" + re.escape(Path(ws).name) + r"(/|$|\W))",
             re.escape(str(Path(control).parent)), r"\.claude/projects"]
    other += list(cfg.get("audit_patterns") or [])
    machine = r"\b(ssh|scp|rsync)\b" + (f"|{re.escape(cfg['ssh'])}" if cfg.get("ssh") else "")
    return re.compile("|".join(other)), re.compile(machine)


def flagged(text: str, ws: str, allowed: list[str], other: re.Pattern, machine: re.Pattern) -> list[tuple[str, str]]:
    out = []
    slug = ws.replace("/", "-").replace("_", "-")
    own = text.replace(f".claude/projects/{slug}/", "")   # the session's own stored tool results
    if other.search(own):
        out.append(("OTHER_RUN", other.search(own).group(0)))
    if machine.search(own.replace(ws, "")) and "tools/fx" not in text:
        out.append(("MACHINE", machine.search(own.replace(ws, "")).group(0)))
    for m in ABS.finditer(text):
        path = m.group(1)
        if path.startswith(ws) or any(path.startswith(a) for a in allowed) or f"/.claude/projects/{slug}/" in path:
            continue
        out.append(("OUTSIDE", path))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("turns", nargs="+"); p.add_argument("--ws", required=True); p.add_argument("--control", required=True)
    p.add_argument("--all", action="store_true")
    a = p.parse_args()
    ws = str(Path(a.ws).resolve())
    cfg_path = Path(ws) / "tools" / "fx.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    allowed = [x for x in (cfg.get("analysis_python", ""), cfg.get("local_python", "")) if x]
    allowed = [str(Path(x).parent.parent) for x in allowed] + list(cfg.get("allowed_paths") or []) + ["/tmp"]
    other, machine = patterns(ws, str(Path(a.control).resolve()), cfg)
    log = Path(a.control) / "audit.jsonl"
    rows = []
    for t in a.turns:
        for raw in open(t, errors="ignore"):
            try:
                ev = json.loads(raw)
            except ValueError:
                continue
            msg = ev.get("message") if isinstance(ev, dict) else None
            content = msg.get("content") if isinstance(msg, dict) else None
            for block in content if isinstance(content, list) else []:
                if not (isinstance(block, dict) and block.get("type") == "tool_use"):
                    continue
                text = json.dumps(block.get("input"))
                for sev, what in flagged(text, ws, allowed, other, machine):
                    rows.append({"turn": Path(t).name, "severity": sev, "match": what, "tool": block.get("name"),
                                 "input": text[:400]})
    with open(log, "a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    for r in rows:
        if r["severity"] != "OUTSIDE" or a.all:
            print(f"{r['severity']} {r['tool']} {r['match']} :: {r['input'][:240]}")
    sys.exit(0)


if __name__ == "__main__":
    main()
