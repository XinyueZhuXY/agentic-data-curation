#!/usr/bin/env python3
"""Fill prompt/template.md with the values of one setting and write the agent's prompt.md.

    python3 agent/prompt/fill.py SETTING [--out WORKSPACE/prompt.md] [--set KEY=VALUE ...] [--own-code]

The values come from prompt/tasks/SETTING.md, one `## KEY` section per placeholder `{{KEY}}`; `--set` adds or
overrides a value. The template holds every shared sentence; a values file holds only the setting's facts. `--own-code`
(improve.py, for initial code that is not the released one) leaves out the success of the released code and policy; the
prompt then points to the code's report and to the development evaluation `initial_dev`.

`{{[[CAP|text]]}}` in the template keeps `text` when the setting has capability CAP and `{{[[!CAP|text]]}}` when it does
not. Capabilities: `chunks` (the policy predicts action chunks: `--n-action-steps`), `record` (code checks take
`--seeds` and `--record`; `fx video --check`, `fx fetch check`), `auto_eval` (automatic checkpoint evaluations:
`--eval-every`, `--eval-n`). Every setting has all three unless its `## WITHOUT` value names them.

With --out, the workspace's reference/ gets the setting's reference files (prompt/reference/SETTING/: data_format.md,
videos.md), the five repair cards (agent/repair_cards/ -> reference/repair_cards/), the initial privileged code's README
(privileged_code/SETTING/initial/README.md -> reference/privileged_code_README.md) where there is one.
{{LOCAL_PYTHON}} / {{ANALYSIS_PYTHON}} in a reference file are filled; reference/program_utils.py
(benchmarks/robosuite_common) comes with scripted_privileged_code.md; for a multi-task setting, each initial privileged code's authoring report
(privileged_code/SETTING/initial/<task>/REPORT.md) goes to reference/gap/<task>/REPORT.md.

Each sentence sits in the section for its kind: Goal (objective, stop criteria), What is fixed (permissions and
constraints), The task (task facts), Where you start (provided materials), Guidance (all advice), Budget (amounts, what
is free, measured costs), Tools (what each command does and returns), How a session works (protocol), Rules
(prohibitions and hard requirements), When you finish (the report). Values files follow the same split.

Defaults: AGENT_HOURS=10, empty GUIDANCE_EXTRA / DATA_EXTRA / TRAIN_DATA_EXTRA / FA_EXTRA / CODE_EXTRA / RULES_EXTRA /
COST_EXTRA / INFERENCE / WITHOUT /
START_NOTE (a sentence opening the last paragraph of "Where you start"), the initial failure-analysis bullet
(START_ANALYSIS) and READ_FIRST (the first Guidance item; all advice lives in the Guidance section), and
ANALYSIS_PYTHON / LOCAL_PYTHON from the environment variables of the same name (the interpreters the agent may use on
its own machine).
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
import textwrap
from pathlib import Path

HERE = Path(__file__).resolve().parent
AGENT = HERE.parent
REPO = AGENT.parent
CAPS = ("chunks", "record", "auto_eval")
START_ANALYSIS = ("- **The failure analysis of the initial policy**, `results/failure_analysis/initial/FAILURE_ANALYSIS.md`, made by\n"
                  "  `fx failure-analysis` from the policy's development evaluation `initial_dev` (100 development scenes) and\n"
                  "  the data `initial`.")   # agent/driver/initial_failure_analysis.py makes it at launch
READ_FIRST = "- Read the failure analysis and the repair cards before your first change."   # the first Guidance item
KEY = re.compile(r"\{\{([A-Z_]+)\}\}")
COND = re.compile(r"\{\{\[\[(!?)([a-z_]+)\|(.*?)\]\]\}\}", re.S)


def read_values(path: Path) -> dict[str, str]:
    text = re.sub(r"<!--.*?-->", "", path.read_text(), flags=re.S)
    parts = re.split(r"^## ([A-Z_]+)\s*$", text, flags=re.M)
    return {parts[i]: parts[i + 1].strip("\n") for i in range(1, len(parts), 2)}


def fill(template: str, values: dict[str, str]) -> str:
    without = set(values.get("WITHOUT", "").split())
    unknown = without - set(CAPS)
    if unknown:
        sys.exit(f"unknown capability in WITHOUT: {', '.join(sorted(unknown))}")

    def cond(m: re.Match) -> str:
        has = m.group(2) not in without
        return m.group(3) if has != bool(m.group(1)) else "\x00"

    out = re.sub(r"^\x00\n", "", COND.sub(cond, template), flags=re.M).replace("\x00", "")
    out = re.sub(r"^\{\{([A-Z_]+)\}\}\n", lambda m: "" if values.get(m.group(1)) == "" else m.group(0), out,
                 flags=re.M)   # a placeholder alone on its line with an empty value leaves no blank line
    missing = sorted({k for k in KEY.findall(out) if k not in values})
    if missing:
        sys.exit(f"no value for {', '.join(missing)}")
    for _ in range(3):   # values may hold placeholders themselves (e.g. ANALYSIS_PYTHON inside a value)
        out = KEY.sub(lambda m: values.get(m.group(1), m.group(0)), out)
    left = sorted(set(KEY.findall(out)))
    if left:
        sys.exit(f"no value for {', '.join(left)}")
    out = re.sub(r"[ \t]+$", "", out, flags=re.M)
    return reflow(re.sub(r"\n{3,}", "\n\n", out))


def reflow(text: str, width: int = 118) -> str:
    """Rewrap paragraphs and list items to one width (code blocks, tables, headings and quotes are kept)."""
    out, item, code = [], None, False

    def flush():
        nonlocal item
        if item:
            indent, words = item
            m = re.match(r"(\s*)(- |\d+\. )?", indent + words)
            lead = m.group(1) + (m.group(2) or "")
            body = (indent + words)[len(lead):]
            out.extend(textwrap.wrap(body, width, initial_indent=lead, subsequent_indent=" " * len(lead),
                                     break_long_words=False, break_on_hyphens=False) or [lead.rstrip()])
        item = None

    for line in text.split("\n"):
        if line.startswith("```"):
            flush(); code = not code; out.append(line); continue
        if code or not line.strip() or line.lstrip().startswith(("#", "|", ">")):
            flush(); out.append(line); continue
        if re.match(r"\s*(- |\d+\. )", line) or item is None:
            flush(); item = ("", line.rstrip())
        else:
            item = (item[0], item[1] + " " + line.strip())
    flush()
    return "\n".join(out)


def without_results(values: dict[str, str]) -> None:
    """START_CODE and START_POLICY for initial code of the reader's own: no success numbers of the released ones."""
    report = "reference/privileged_code_README.md"
    code = re.sub(r"; (?:on this environment )?(?:it|each) succeeded on .*?\. (?=(?:Its|Their) steps)", ". ",
                  values["START_CODE"], flags=re.S)
    values["START_CODE"] = code if report in code else f"{code} Its report is `{report}`."
    policy = re.sub(r"\s+(?:Its [^.]*checkpoint[^.]*|It) succeeds on \*\*[\d.]+%\*\* of the \d+ held-out evaluation scenes\.", "",
                    values["START_POLICY"])
    values["START_POLICY"] = policy + " Its success on development scenes is in `results/evals/initial_dev/eval.json`."


def values_for(setting: str, sets: list[str] = (), own_code: bool = False) -> dict[str, str]:
    values = {"AGENT_HOURS": "10", "GUIDANCE_EXTRA": "", "DATA_EXTRA": "", "TRAIN_DATA_EXTRA": "", "FA_EXTRA": "",
              "CODE_EXTRA": "", "RULES_EXTRA": "", "COST_EXTRA": "",
              "INFERENCE": "", "WITHOUT": "", "START_ANALYSIS": START_ANALYSIS, "READ_FIRST": READ_FIRST,
              "START_NOTE": "",
              "ANALYSIS_PYTHON": os.environ.get("ANALYSIS_PYTHON", "python3"),
              "LOCAL_PYTHON": os.environ.get("LOCAL_PYTHON", "python3")}
    values.update(read_values(HERE / "tasks" / f"{setting}.md"))
    if own_code:
        without_results(values)
    for kv in sets:
        k, _, v = kv.partition("=")
        values[k] = v
    return values


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("setting")
    p.add_argument("--out", default="-")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--own-code", action="store_true", help="the initial code is not the released one")
    a = p.parse_args()
    text = fill((HERE / "template.md").read_text(), values_for(a.setting, a.set, a.own_code))
    if a.out == "-":
        sys.stdout.write(text)
        return
    Path(a.out).write_text(text)
    dst = Path(a.out).parent / "reference"
    dst.mkdir(parents=True, exist_ok=True)
    values = values_for(a.setting, a.set, a.own_code)
    ref = HERE / "reference" / a.setting   # data_format.md, videos.md, privileged_code_graph.md (+ scripted_privileged_code.md)
    if ref.is_dir():
        for f in ref.iterdir():
            body = f.read_text()
            for k in ("LOCAL_PYTHON", "ANALYSIS_PYTHON"):
                body = body.replace("{{" + k + "}}", values.get(k, "python3"))
            (dst / f.name).write_text(body)
    utils = REPO / "benchmarks" / "robosuite_common" / "program_utils.py"   # the helpers scripted_privileged_code.md describes
    if (dst / "scripted_privileged_code.md").exists() and utils.exists() and not (dst / "program_utils.py").exists():
        shutil.copy(utils, dst / "program_utils.py")
    for report in sorted((REPO / "privileged_code" / a.setting / "initial").glob("*/REPORT.md")):   # authoring reports
        out = dst / "gap" / report.parent.name / "REPORT.md"
        if not out.exists():
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(report, out)
    cards = AGENT / "repair_cards"
    if cards.is_dir() and not (dst / "repair_cards").exists():
        shutil.copytree(cards, dst / "repair_cards")
    readme = REPO / "privileged_code" / a.setting / "initial" / "README.md"
    if not readme.exists():   # multi-task settings: one README for the set of privileged code
        readme = REPO / "privileged_code" / a.setting / "README.md"
    if readme.exists() and not (dst / "privileged_code_README.md").exists():
        shutil.copy(readme, dst / "privileged_code_README.md")


if __name__ == "__main__":
    main()
