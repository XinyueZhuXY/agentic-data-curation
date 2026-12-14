#!/usr/bin/env python3
"""Fill every setting's prompt and check it.

    python3 agent/prompt/check_prompts.py [--write-generated] [SETTING ...]

--write-generated also writes each setting's filled prompt to generated/<setting>.md (default environment values).

Checks, per setting:
  - no unfilled placeholder (`{{KEY}}`, `{{[[cap|...]]}}`);
  - the title has the shared form `# Improve a/an <policy> on <task>`;
  - every fx command, and every option of the full toolset, is in the prompt, except the options of a capability the
    setting names in `## WITHOUT` (chunks: --n-action-steps; record: code-check --seeds/--record, --check;
    auto_eval: --eval-every/--eval-n);
  - every shared sentence of the template (the text between placeholders) is in the prompt word for word;
  - none of the internal terms the prompts avoid ("student", "teacher", "expert", "demonstrator", "round0") in prose
    (code spans and blocks excepted), and no internal
    names ("recipe C", "digital twin", "RSS");
  - every reference file the prompt or the setting's reference docs name (`reference/<path>`, or a bare `<doc>.md`)
    has a source: prompt/reference/SETTING/; privileged_code_README.md: privileged_code/SETTING/(initial/)README.md
    (not checked for a setting whose initial code is still to be written);
    program_utils.py: benchmarks/robosuite_common/; repair_cards/: agent/repair_cards/; gap/<task>/REPORT.md:
    privileged_code/SETTING/initial/<task>/REPORT.md (`<task>`: every task folder of initial/ has one).
Exits 1 when any check fails.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fill import CAPS, COND, KEY, fill, values_for  # noqa: E402

COMMANDS = ["status", "code-check", "collect", "select", "train", "eval", "submit", "video", "fetch",
            "failure-analysis", "visibility", "log", "kill"]
OPTIONS = {   # command -> [(option, capability it needs or None)]
    "code-check": [("--n", None), ("--start", None), ("--seeds", "record"), ("--record", "record"),
                     ("--action-noise", None), ("--perturb", None), ("--perturb-share", None)],
    "collect": [("--action-noise", None), ("--perturb", None), ("--perturb-share", None)],
    "train": [("--data", None), ("--seed", None), ("--probe", None), ("--steps", None), ("--eval-every", "auto_eval"),
              ("--eval-n", "auto_eval")],
    "eval": [("--n", None), ("--start", None), ("--record", None), ("--n-action-steps", "chunks")],
    "submit": [("--n-action-steps", "chunks")],
    "visibility": [("--data", None), ("--eval", None), ("--check", "record"), ("--seeds", None), ("--episodes", None),
                   ("--stride", None), ("--objects", None)],
}
OLD_WORDS = re.compile(r"\b(students?|teachers?|experts?|demonstrators?|round0\w*)\b", re.I)
INTERNAL = re.compile(r"recipe \"?C\"?\b|digital twin|\bRSS\b")


def prose(text: str) -> str:
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    return re.sub(r"`[^`]*`", " ", text)


def flat(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def shared_chunks(template: str) -> list[str]:
    """The template's own sentences: the text between placeholders and conditionals, long enough to matter."""
    parts = re.split(r"\{\{\[\[.*?\]\]\}\}|\{\{[A-Z_]+\}\}", template, flags=re.S)
    return [flat(p) for p in parts if len(flat(p)) > 30]


def tool_line(text: str, cmd: str) -> str:
    block = re.search(r"```\n(.*?)```", text, flags=re.S)
    lines = [l for l in (block.group(1) if block else "").splitlines() if l.startswith(f"tools/fx {cmd} ")
             or l.startswith(f"tools/fx {cmd}\t") or l.strip() == f"tools/fx {cmd}"]
    return lines[0] if lines else ""


def check(setting: str, template: str) -> list[str]:
    values = values_for(setting)
    text = fill(template, values)
    without = set(values.get("WITHOUT", "").split())
    errs = []
    if KEY.search(text) or "{{[[" in text or "]]}}" in text:
        errs.append("unfilled placeholder")
    title = text.splitlines()[0]
    if not re.fullmatch(r"# Improve an? [^\s].* on [^\s].*", title):
        errs.append(f"title not in the shared form: {title!r}")
    for cmd in COMMANDS:
        line = tool_line(text, cmd)
        if not line:
            errs.append(f"command missing from the tool list: fx {cmd}")
            continue
        for opt, cap in OPTIONS.get(cmd, []):
            present = re.search(rf"(?<![\w-]){re.escape(opt)}(?![\w-])", line) is not None
            if cap in without:
                if present:
                    errs.append(f"fx {cmd} lists {opt} although the setting has no {cap}")
            elif not present:
                errs.append(f"fx {cmd} misses {opt}")
    for cmd in COMMANDS:
        if f"`fx {cmd}" not in text:
            errs.append(f"no description of fx {cmd}")
    ftext = flat(text)
    for chunk in shared_chunks(COND.sub(lambda m: "{{X}}", template)):
        if chunk not in ftext:
            errs.append(f"shared text changed or missing: {chunk[:70]!r}")
    for m in OLD_WORDS.finditer(prose(text)):
        errs.append(f"term not used in the paper, in prose: {m.group(0)!r}")
    for m in INTERNAL.finditer(text):
        errs.append(f"internal name: {m.group(0)!r}")
    for doc in sorted(reference_paths(setting, text)):   # every reference file has a source
        if not has_source(setting, doc):
            errs.append(f"reference file without a source: {doc}")
    return errs


def reference_paths(setting: str, text: str) -> set[str]:
    """reference/<path> named in the prompt or in the setting's reference docs, and bare `<doc>.md` names in the prompt
    (files the agent writes or tools make are not reference files)."""
    docs = [text] + [f.read_text() for f in sorted((HERE / "reference" / setting).glob("*.md"))]
    paths = {m for d in docs for m in re.findall(r"`reference/([^`\s]+)`", d)}
    paths |= set(re.findall(r"`([a-z_]+\.md)`", text)) - {"prompt.md"}
    paths |= {m for m in re.findall(r"`(gap/[^`\s]+)`", text)}
    return {p for p in paths if p}


def has_source(setting: str, path: str) -> bool:
    root = HERE.parents[1]
    if path == "privileged_code_README.md":
        if not (root / "privileged_code" / setting / "final").is_dir():   # the reader writes the initial code
            return True
        return any((root / "privileged_code" / setting / sub / "README.md").exists() for sub in ("initial", "."))
    if path == "program_utils.py":
        return (root / "benchmarks" / "robosuite_common" / "program_utils.py").exists()
    if path.startswith("repair_cards/"):
        cards = root / "agent" / "repair_cards"
        return cards.is_dir() and (path == "repair_cards/" or (cards / path.split("/", 1)[1]).exists())
    if path.startswith("gap/"):   # fill.py copies privileged_code/SETTING/initial/<task>/REPORT.md -> reference/gap/<task>/
        task, _, rest = path[len("gap/"):].partition("/")
        base = root / "privileged_code" / setting / "initial"
        tasks = [d for d in base.iterdir() if d.is_dir()] if base.is_dir() and task in ("", "<task>") else [base / task]
        return bool(tasks) and all((d / (rest or "REPORT.md")).exists() for d in tasks)
    return (HERE / "reference" / setting / path).exists()


def main() -> None:
    template = (HERE / "template.md").read_text()
    args = [a for a in sys.argv[1:] if a != "--write-generated"]
    settings = args or sorted(p.stem for p in (HERE / "tasks").glob("*.md"))
    if "--write-generated" in sys.argv:   # generated/<setting>.md: the filled prompts, for reading (source: template + tasks/)
        (HERE / "generated").mkdir(exist_ok=True)
        for s in settings:
            (HERE / "generated" / f"{s}.md").write_text(fill(template, values_for(s)))
    bad = 0
    for s in settings:
        values = values_for(s)
        errs = check(s, template)
        without = values.get("WITHOUT", "").split()
        title = fill(template, values).splitlines()[0]
        status = "ok" if not errs else f"{len(errs)} problem(s)"
        print(f"{s:46s} {status:14s} {title[2:]}" + (f"  [without: {', '.join(without)}]" if without else ""))
        for e in errs:
            print(f"    - {e}")
        bad += bool(errs)
    print(f"{len(settings) - bad}/{len(settings)} settings pass")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
