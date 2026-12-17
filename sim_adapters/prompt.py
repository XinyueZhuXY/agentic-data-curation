"""Assemble an agent's prompt and its companion texts from a template and a backend's facts.

The templates (`sim_adapters/prompts/graph.md`, `code.md`) are the same for every simulator.
Everything simulator-specific arrives through the backend: the state schema, the
measured briefing, runtime notes, the rollout command and the tool surface.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Mapping

from sim_adapters import briefing as briefing_md
from sim_adapters import profiles
from sim_adapters.spec import acceptance_threshold, pool_text, speed_text

TEMPLATES = Path(__file__).resolve().parent / "prompts"
MAX_INLINE_BRIEFING = 60000
PERCEPTION_ERROR_NOTE = (
    "Camera and robot-state observations carry errors similar to a real RGB-D setup "
    "(calibration, depth-sensor and robot-calibration error, different in every episode), "
    "so do not assume they are exact."
)
#: Graph prompt styles: `clean` (the default) and `legacy` (the prompt the released initial privileged code was
#: written with).
STYLES = ("clean", "legacy")
DEFAULT_STYLE = "clean"
NO_BRIEFING = (
    "No briefing was generated for this run. Measure the controller, the success predicate, "
    "the reset distribution and the model geometry yourself before you start tuning, and "
    "check whether repeated runs reproduce."
)


def as_json(value: Any) -> str:
    return json.dumps(value, indent=2, sort_keys=True)


def has_perception_errors(task: Mapping[str, Any]) -> bool:
    return bool((task.get("environment") or {}).get("perception_perturbation"))


def policy_surface(task: Mapping[str, Any], mode: str, schema: Mapping[str, Any]) -> str:
    who = "graph" if mode == "graph" else "policy"
    if profiles.is_hybrid(task):
        source = ("" if mode == "graph" else
                  " `Policy.act` receives the camera observation (with the robot state) and the privileged "
                  "simulator state.")
        return ("## Runtime policy surface\n\n" + profiles.HYBRID_NOTE + source + "\n\n"
                + (PERCEPTION_ERROR_NOTE + "\n\n" if has_perception_errors(task) else "")
                + f"The {who}-visible observation schema (cameras and robot, plus the simulator state "
                  "under `simulator_state`) is:")
    if profiles.is_vision(task):
        if mode == "graph":
            source = ("Direct privileged `sim.*` scene queries are absent and forbidden.")
        else:
            source = ("`Policy.act` receives the camera observation and `state=None`; the "
                      "privileged state is never passed to the policy.")
        return (
            "## Vision-only runtime policy surface\n\n"
            "All task-relevant object and fixture localization must originate from camera "
            "observations through detection, segmentation, metric depth, point clouds, and "
            "geometry. Privileged simulator state is available only to the external harness "
            "evaluator for debugging and scoring. It must never enter "
            f"{who} inputs, outputs, routing, motion targets, retries, verification decisions, or "
            f"completion decisions. {source}\n\n"
            + (PERCEPTION_ERROR_NOTE + "\n\n" if has_perception_errors(task) else "")
            + f"The {who}-visible observation schema is:"
        )
    if mode == "graph":
        return ("At every control step the graph may query the registered read-only privileged "
                "simulator tools. Runtime inspection produced the exact read-only schema below; "
                "do not guess identifiers that are not listed.")
    return ("At every control step the policy receives all named privileged simulator state "
            "exposed by the backend. Runtime inspection produced the exact names below; do not "
            "guess names that are not listed. Arrays and nested mappings are read-only.")


TOOLS_CONTRACT = (
    "Write `policy.py` defining `class Policy` with `run(self, tools)`. It is called once per "
    "episode and drives the whole episode: `tools.call(name, **arguments)` calls one of the "
    "robot, motion and perception tools listed in the briefing (the same tools a graph would "
    "use, under the same profile rule), and returns its result. Return from `run` when you are "
    "done; the scene then settles and the native success predicate is scored. Set "
    "`self.events` (JSON-safe) and `self.terminal_reason` for the report. A tool the profile "
    "forbids is refused at call time and voids the episode."
)


def policy_contract(action_spec: Mapping[str, Any], form: str = "step") -> str:
    if form == "tools":
        return TOOLS_CONTRACT
    return (
        "Write `policy.py` defining `class Policy`. `Policy.reset(self)` starts a new episode. "
        "`Policy.act(self, observation, state)` returns exactly one action. The runner "
        "reads optional `policy.events` (JSON-safe audit events) and `policy.terminal_reason`. "
        "Setting `policy.done = True` asks the runner to end the episode early.\n\n"
        f"Action contract:\n\n```json\n{as_json(action_spec)}\n```"
    )


def render_skill_catalog(task: Mapping[str, Any], allowed: Any,
                         names_only: bool = False) -> tuple[str, str, dict[str, Path]]:
    """Rank active skill bundles against the task text.

    Returns the inline prompt excerpt, the full `skill_catalog.md`, and each listed
    skill's bundle directory (copied into the workspace). Discovery, not strategy
    selection: the agent still chooses what to build. With `names_only` the excerpt names
    the likely skills without their descriptions (those stay in `skill_catalog.md`).
    """
    try:
        from gap.skills import load_registry_set, resolve_registries

        resolved = resolve_registries(profiles.skill_paths(task) or None, required=False, cwd=Path.cwd())
        registry = load_registry_set(resolved)
        skills = list(registry.list_skills(kind="skill"))
        if allowed is not None:
            skills = [info for info in skills
                      if all(allowed(name) for name in (info.meta.allowed_tools or []))]
    except (ImportError, FileNotFoundError, RuntimeError, ValueError) as error:
        note = f"Skill catalog unavailable: {type(error).__name__}: {error}"
        return note, note + "\n", {}
    if not skills:
        return "No registered skill bundles were discovered.", "No registered skills.\n", {}

    task_text = json.dumps(task, sort_keys=True).lower().replace("_", " ").replace("-", " ")
    task_tokens = set(re.findall(r"[a-z][a-z0-9]+", task_text))
    stop = {"the", "and", "with", "from", "that", "this", "into", "then", "must",
            "task", "true", "false", "body", "geom", "robot", "object"}
    task_tokens -= stop

    def score(info: Any) -> int:
        name_tokens = set(info.name.replace("-", " ").replace("_", " ").split())
        tags = {str(value).lower() for value in info.meta.tags}
        description = set(re.findall(r"[a-z][a-z0-9]+", info.meta.description.lower()))
        return (4 * len(name_tokens & task_tokens) + 2 * len(tags & task_tokens)
                + len((description - stop) & task_tokens))

    ranked = sorted(skills, key=lambda info: (-score(info), info.name))
    likely = [info for info in ranked if score(info) > 0][:12] or ranked[:12]
    if names_only:
        inline = ["Likely relevant registered skills (ranking is a discovery aid, not a mandate):", ""]
        inline += [f"- `{info.name}`" for info in likely]
        inline += ["", "`skill_catalog.md` describes every registered skill (each copied under `skills/<name>/`).",
                   "", "Read it and each selected bundle's full `SKILL.md` before implementing its phase. "
                   "Descriptions alone omit hard rules."]
    else:
        inline = ["Likely relevant registered skills (ranking is a discovery aid, not a mandate):"]
        inline += [f"- `{info.name}` — {info.meta.description}" for info in likely]
        inline += ["", "Read `skill_catalog.md` and each selected bundle's full `SKILL.md` "
                   "before implementing its phase. Descriptions alone omit hard rules."]

    lines = ["# Active GAP skill catalog", "",
             "> **Local copies.** Every skill below is copied into this workspace under "
             "`skills/<name>/` (its `SKILL.md`, `examples/`, scripts and references). Read them "
             "there.", "",
             "Generated from the registries active for this workspace. Likely matches are "
             "listed first. Ranking does not prescribe graph topology.", ""]
    likely_names = {info.name for info in likely}
    for info in likely + [info for info in ranked if info.name not in likely_names]:
        meta = info.meta
        lines += [f"## {info.name}", "", meta.description.strip(), "",
                  f"- Contract: `skills/{info.name}/SKILL.md`",
                  f"- Tags: {', '.join(meta.tags) or '—'}",
                  f"- Required inputs: {json.dumps(meta.required_inputs, sort_keys=True)}",
                  f"- Produces outputs: {json.dumps(meta.produces_outputs, sort_keys=True)}",
                  f"- Exit conditions: {json.dumps(meta.exit_conditions, sort_keys=True)}"]
        if meta.hard_rules:
            lines += ["- Hard rules:"] + [f"  - {rule}" for rule in meta.hard_rules]
        lines.append("")
    bundles = {info.name: Path(info.bundle_dir) for info in ranked}
    if task.get("skill_list") is False:     # the task asks for no ranked list in the prompt: one pointer line
        inline = ["The registered skills are listed in `skill_catalog.md` (each copied under `skills/<name>/`). "
                  "Read a bundle's full `SKILL.md` before implementing its phase."]
    return "\n".join(inline), "\n".join(lines).rstrip() + "\n", bundles


def graph_task_context(task: Mapping[str, Any], schema: Mapping[str, Any], briefing: str | None) -> str:
    vision = profiles.is_vision(task)
    if profiles.is_hybrid(task):
        contract = ("## Observation contract\n\n" + profiles.HYBRID_NOTE + " "
                    + ((PERCEPTION_ERROR_NOTE + " ") if has_perception_errors(task) else "")
                    + "The observation schema (cameras and robot, plus the simulator state under "
                      "`simulator_state`) is:\n\n```json\n")
    else:
        contract = (("## Vision policy observation contract\n\n" if vision else "## Exact simulator naming\n\n")
                    + ((PERCEPTION_ERROR_NOTE + " ") if vision and has_perception_errors(task) else "")
                    + ("The graph receives calibrated camera observations only. The schema below is the "
                       "complete graph-visible observation surface; full privileged state remains in the "
                       "separate evaluator/debug artifacts and is never graph dataflow:\n\n```json\n"
                       if vision else
                       "Use these identifiers in privileged-state checkpoints; backend identifiers are "
                       "grounding evidence, not graph dataflow:\n\n```json\n"))
    return (
        "# Grounded graph task context\n\n"
        f"Task: {task.get('language_description') or task['goal']}\n\n"
        f"Final goal: {' '.join(filter(None, (task['goal'], speed_text(task))))}\n\n"
        "Success is the environment's native success predicate. How the graph is divided into "
        "subgraphs is yours to decide.\n\n"
        + contract
        + as_json(schema)
        + "\n```\n\n## Measured task facts\n\n"
        + (briefing or "No measured simulator briefing was generated.")
        + ("\n\nAuthor an executable GAP workflow using only the active camera-based "
           "skill registry. " if vision else
           "\n\nAuthor an executable GAP workflow using the active camera-based skill registry and "
           "the simulator's `sim.*` tools. " if profiles.is_hybrid(task) else
           "\n\nAuthor an executable GAP workflow using the active privileged-simulation "
           "skill registry. ")
        + "Prefer existing reusable skills; use a generated skill only for one genuinely "
          "missing capability. Attach postcondition checkpoints where they help you see "
          "what failed.\n"
    )


def resolve(template: str, values: Mapping[str, str]) -> str:
    """Substitute `{{MARKER}}`s; a marker left over is a typo and is refused."""
    result = template
    for marker, value in values.items():
        result = result.replace("{{" + marker + "}}", value)
    leftover = sorted(set(re.findall(r"\{\{[A-Z_]+\}\}", result)))
    if leftover:
        raise ValueError(f"prompt template has unsubstituted marker(s) {', '.join(leftover)}; "
                         f"known markers are {', '.join(sorted(values))}")
    return result


def learnability_section(task: Mapping[str, Any]) -> str:
    """The shared demonstration-quality rules (`prompts/learnability.md`) when the task's artifact is privileged code
    whose episodes train a policy (`code_for_imitation`); empty otherwise. The policy's cameras are the task's
    cameras, at `policy_image_size` (default 320×180)."""
    if not task.get("code_for_imitation"):
        return ""
    cams = [f"`{c}`" for c in task.get("environment", {}).get("cameras", [])]
    cams_text = " and ".join([", ".join(cams[:-1]), cams[-1]] if len(cams) > 1 else cams) or "the task's cameras"
    text = ((TEMPLATES / "learnability.md").read_text().strip()
            .replace("{cameras}", cams_text).replace("{image_size}", task.get("policy_image_size", "320×180")))
    return "\n" + text + "\n\nYour final report gives one line per rule saying how your artifact meets it.\n"


def task_sections(task: Mapping[str, Any]) -> str:
    """Task-specific prompt sections: `prompt_sections` = [{"title": ..., "file": path}], each rendered as its own
    `## title` section after the learnability rules (e.g. the object types of a task and suggested strategies)."""
    out = ""
    for sec in task.get("prompt_sections") or []:
        out += f"\n## {sec['title']}\n\n" + Path(sec["file"]).read_text().strip() + "\n"
    return out


def legacy_seed_section(seed: Mapping[str, Any] | None) -> str:
    """The "Starting graph" section of the legacy graph prompt; empty without --seed-graph."""
    if not seed:
        return ""
    return ("\n## Starting graph\n\n"
            "`workflow/` already holds a working graph: start from it, keep what works, and change what the task "
            "needs. " + (seed.get("note") or "").strip() + "\n")


def seed_section(seed: Mapping[str, Any] | None) -> str:
    """The "Starting graph" paragraph of a workspace built with --seed-graph; empty otherwise."""
    if not seed:
        return ""
    note = (seed.get("note") or "").strip()
    return ("\n### Starting graph\n\n"
            "`workflow/` already holds a working graph: start from it, keep what works, and change what the task "
            "needs.\n" + (f"\n{note}\n" if note else ""))


def _demote(text: str) -> str:
    """Move every markdown heading one level down (a `## ` section becomes a `### ` subsection)."""
    return re.sub(r"(?m)^(#+) ", lambda m: "#" + m.group(1) + " ", text)


def _cameras_line(task: Mapping[str, Any]) -> str:
    graph_profile = task.get("graph_profile") if isinstance(task.get("graph_profile"), Mapping) else {}
    cams = graph_profile.get("cameras") or (task.get("environment") or {}).get("cameras") or []
    if not cams:
        return ""
    size = (f", {graph_profile['camera_width']} x {graph_profile['camera_height']} pixels"
            if graph_profile.get("camera_width") and graph_profile.get("camera_height") else "")
    return "Cameras: " + ", ".join(f"`{c}`" for c in cams) + size + "."


def _state_scope(task: Mapping[str, Any]) -> str:
    state = task.get("privileged_state") or {}
    if not state.get("scope"):
        return ""
    return f"The simulator state is {'read-only' if state.get('read_only') else 'readable'}: {state['scope']}."


def _bullets(items: list[str]) -> str:
    return "\n".join(f"- {item}" for item in items if item)


def _surface_description(task: Mapping[str, Any]) -> str:
    """What the graph observes (section 2), with the schema left in `state_schema.json`."""
    errors = PERCEPTION_ERROR_NOTE if has_perception_errors(task) else ""
    if profiles.is_hybrid(task):
        return profiles.HYBRID_NOTE + "\n\n" + _bullets([
            _cameras_line(task), errors, _state_scope(task),
            "The graph-visible observation schema (cameras and robot, plus the simulator state under "
            "`simulator_state`) is in `state_schema.json`."])
    if profiles.is_vision(task):
        return "The graph receives calibrated camera observations and the robot state only.\n\n" + _bullets([
            _cameras_line(task), errors,
            "`state_schema.json` is the complete graph-visible observation surface.",
            "Full privileged state remains in the separate evaluator/debug artifacts (`debug_state_schema.json`) "
            "and is never graph dataflow."])
    return ("At every control step the graph may query the registered read-only privileged simulator tools.\n\n"
            + _bullets([_state_scope(task),
                        "Runtime inspection produced the exact read-only schema in `state_schema.json`."]))


def _surface_rules(task: Mapping[str, Any]) -> list[str]:
    """The profile's rules about privileged state (section 3); empty when the profile has none."""
    if profiles.is_hybrid(task):
        return []
    if profiles.is_vision(task):
        return ["All task-relevant object and fixture localization must originate from camera observations "
                "through detection, segmentation, metric depth, point clouds, and geometry.",
                "Privileged simulator state is available only to the external harness evaluator for debugging and "
                "scoring. It must never enter graph inputs, outputs, routing, motion targets, retries, verification "
                "decisions, or completion decisions.",
                "Direct privileged `sim.*` scene queries are absent and forbidden."]
    return ["Use the identifiers in `state_schema.json`; do not guess identifiers that are not listed."]


def _report_state(task: Mapping[str, Any]) -> str:
    """How the development reports' privileged state relates to what the graph observes (section 5)."""
    if profiles.is_vision(task):
        return ("Privileged simulator state is available in the development reports for debugging; the program "
                "itself sees only cameras and proprioception.\n\n"
                "This is the evaluator's view, for debugging only; a vision policy never observes it.")
    return ("The development reports also carry the simulator's privileged state for debugging; at run time the graph "
            "reads the simulator state that section 2 describes.")


def tools_reference(measured: Mapping[str, Any] | None, surface: Mapping[str, Any] | None) -> str:
    """`tools.md`: the measured tool contract of this runtime and the profile's tool rule."""
    runtime = (measured or {}).get("graph_runtime") or {}
    out = ["# Tools", "", "The graph's tool surface in this workspace, measured from the installed runtime.", ""]
    contract = briefing_md.part(measured, "graph_runtime")
    if contract:
        out += [re.sub(r"(?m)^### ", "## ", contract), ""]
    extra = {k: v for k, v in runtime.items() if k not in ("pose_contract", "tools", "checkpoints") and v}
    if extra:
        out += ["## Profile notes", ""]
        for key, value in extra.items():
            items = value if isinstance(value, list) else [value]
            out += [f"- `{key}`: " + "; ".join(str(v) for v in items)]
        out.append("")
    if surface:
        out += ["## The profile's tool rule", "", f"- profile: `{surface.get('profile')}`"]
        if surface.get("forbidden_runtime_rule"):
            out.append(f"- refused: {surface['forbidden_runtime_rule']}")
        if surface.get("allowed_sim_tools"):
            out.append("- read-only `sim.*` tools the profile admits: "
                       + ", ".join(f"`{name}`" for name in surface["allowed_sim_tools"]))
        out.append("")
    if len(out) == 4:
        out += ["The adapter does not describe its tools beyond the profile rule; `./check_tools.sh` lists what "
                "the runtime registers.", ""]
    return "\n".join(out).rstrip() + "\n"


def _tools_short(measured: Mapping[str, Any] | None) -> str:
    tools = ((measured or {}).get("graph_runtime") or {}).get("tools") or {}
    head = "Every tool's status and contract is in `tools.md`."
    if not tools:
        return head
    ready = [name for name, status in tools.items() if str(status).startswith("available")]
    absent = [name for name in tools if name not in ready]
    text = head + " In short:\n\nAvailable:\n\n" + _bullets([f"`{name}`" for name in ready])
    if absent:
        text += "\n\nNot available on this runtime:\n\n" + _bullets([f"`{name}`" for name in absent])
    return text


_KEY_VALUE = re.compile(r"^- (`[^`]+`|[A-Za-z][^:`]{0,40}): (.+)$")


def _key_value_table(text: str) -> str:
    """Turn each run of two or more `- key: value` bullets into a two-column table."""
    out: list[str] = []
    run: list[tuple[str, str]] = []

    def flush() -> None:
        if len(run) >= 2:
            if out and out[-1].strip():
                out.append("")
            out.extend(["| setting | value |", "| --- | --- |"] + [f"| {k} | {v} |" for k, v in run])
        else:
            out.extend(f"- {k}: {v}" for k, v in run)
        run.clear()

    for line in text.splitlines():
        match = _KEY_VALUE.match(line)
        if match:
            run.append((match.group(1), match.group(2)))
            continue
        flush()
        out.append(line)
    flush()
    return "\n".join(out)


def _flatten_subheadings(text: str) -> str:
    """Sub-headings inside a briefing section become plain lead-in lines, so the prompt keeps two heading levels."""
    return re.sub(r"(?m)^#{2,} (.+)$", r"\1:", text)


_LIST_ITEM = re.compile(r"^(\s*)([-*]|\d+\.) ")


def reflow(text: str, width: int = 118) -> str:
    """Re-wrap prose paragraphs, list items and block quotes to `width`; headings, tables and code stay as written.

    Inline code spans are never split across lines."""
    import textwrap

    def fill(body: str, first: str, rest: str) -> str:
        protected = re.sub(r"`[^`]*`", lambda m: m.group(0).replace(" ", "\x00"), " ".join(body.split()))
        wrapped = textwrap.fill(protected, width=width, initial_indent=first, subsequent_indent=rest,
                                break_long_words=False, break_on_hyphens=False)
        return wrapped.replace("\x00", " ")

    out: list[str] = []
    block: list[str] = []
    item: tuple[str, str, list[str]] | None = None

    def flush_item() -> None:
        nonlocal item
        if item is not None:
            first, rest, body = item
            out.append(fill(" ".join(body), first, rest))
            item = None

    def flush_block() -> None:
        flush_item()
        if block:
            if all(line.startswith(">") for line in block):
                out.append(fill(" ".join(line.lstrip("> ") for line in block), "> ", "> "))
            else:
                out.append(fill(" ".join(block), "", ""))
            block.clear()

    fenced = False
    for line in text.splitlines():
        if line.startswith("```"):
            flush_block()
            fenced = not fenced
            out.append(line)
            continue
        if fenced or not line.strip() or line.startswith(("#", "|")):
            flush_block()
            out.append(line)
            continue
        match = _LIST_ITEM.match(line)
        if match:
            flush_block()
            indent, marker = match.group(1), match.group(2)
            item = (f"{indent}{marker} ", indent + " " * (len(marker) + 1), [line[match.end():]])
        elif item is not None:
            item[2].append(line.strip())
        else:
            block.append(line.strip())
    flush_block()
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip() + "\n"


def graph_values(task: Mapping[str, Any], *, run_dir: Path, measured: Mapping[str, Any] | None,
                 briefing_text: str | None, skill_inline: str, backend: Any,
                 seed: Mapping[str, Any] | None, reference_files: list[str]) -> dict[str, str]:
    """The markers of `prompts/graph.md`: the task, the robot, the rules, building, testing and finishing, each
    stated once; bulky reference material stays in the workspace files the prompt names."""
    evaluation = task["evaluation"]
    development, final = evaluation["splits"]["development"], evaluation["splits"]["final"]
    comparator = evaluation["comparator"]
    runtime = (measured or {}).get("graph_runtime") or {}
    description = (task.get("language_description") or task["goal"]).strip()

    summary = description
    if task.get("language_description"):
        summary += f"\n\n{task['goal']}"
    if speed_text(task):
        summary += f"\n\n{speed_text(task)}"

    success = ("Success is the environment's native success predicate, nothing else.\n\n"
               "Checkpoints are diagnostic feedback, not alternative success definitions.")
    expansion = briefing_md.part(measured, "success")
    if expansion:
        success += "\n\nMeasured, it is:\n\n" + expansion

    development_rate = f"{comparator} {evaluation['acceptance_success_rate']:.0%}"
    target = "\n".join([
        f"A success rate {development_rate} on the full development split. The final split is held out and run once.",
        "",
        "| | development | final (held-out) |",
        "| --- | --- | --- |",
        f"| seeds | {pool_text(task, 'development')} | {pool_text(task, 'final')} |",
        f"| trials | {development['num_trials']} | {final['num_trials']} |",
        f"| horizon (control steps) | {development['horizon']} | {final['horizon']} |",
        f"| passes at | {development_rate} | {comparator} {acceptance_threshold(task, 'final'):.0%} |",
    ])

    reset = briefing_md.part(measured, "reset_distribution")
    pointers = []
    if reset:
        varies = reset.split("\n\n", 1)[0].strip()
        pointers = ["`briefing.md` (\"What the reset distribution randomizes\") gives each varying quantity's range "
                    "and its distance from the robot's base.",
                    "`briefing.json` has every row."]
    elif measured:
        varies = "The briefing does not report the reset distribution."
    else:
        varies = ""   # section 2 says no briefing was generated
    if "randomization.md" in reference_files:
        pointers.append("`randomization.md` describes what the episodes randomize.")
    if pointers:
        varies = (varies + "\n\n" if varies else "") + _bullets(pointers)
    if varies:
        varies = f"\n### What changes between episodes\n\n{varies}\n"

    parts = ("\n### The parts\n\nThe static size and shape of every body (each geom's type, half extents and pose "
             "in its body frame) are in `briefing.md` (\"Model geometry\").\n"
             if briefing_md.part(measured, "kinematics") else "")

    robot = []
    if runtime.get("pose_contract"):
        robot.append("### Frames\n\n" + _bullets(list(runtime["pose_contract"])))
    control = briefing_md.part(measured, "control")
    if control:
        robot.append("### How one action becomes motion\n\n" + _key_value_table(control))
    embodiment = briefing_md.part(measured, "embodiment")
    if embodiment:
        robot.append("### What you are commanding\n\n" + _flatten_subheadings(embodiment))
    if not measured:
        robot.append("### The briefing\n\n" + NO_BRIEFING)

    rules = ["Never edit physics state, the reset distribution, horizon, success predicate, or evaluator.",
             *_surface_rules(task),
             "All task-strategy simulator trials must execute the GaP workflow through the graph rollout command. "
             "Temporary diagnosis must still execute through graph nodes.",
             "Do not step the environment from an ad-hoc probe, OSC loop, notebook or separate controller.",
             "Do not hide the complete task in one script node.",
             "Only the native success predicate counts as success.",
             "Do not call `gap generate`, configure Vertex or OpenRouter, or launch another LLM to construct "
             "the graph."]

    checks = runtime.get("checkpoints") or []
    determinism = briefing_md.part(measured, "determinism")
    learn = learnability_section(task)
    notes = backend.runtime_notes("graph")
    return {
        "RUN_DIR": str(run_dir.resolve()),
        "TASK_SUMMARY": summary,
        "SUCCESS": success,
        "TARGET": target,
        "VARIES": varies,
        "PARTS": parts,
        "TASK_SECTIONS": _demote(task_sections(task)),
        "SURFACE": _surface_description(task),
        "ROBOT": "".join(f"\n{block}\n" for block in robot),
        "RULES": "\n".join(f"{i}. {rule}" for i, rule in enumerate(rules, 1)),
        "LEARNABILITY": _demote(learn),
        "RUNTIME_NOTES": f"\n{notes}\n" if notes else "",
        "SEED_GRAPH": seed_section(seed),
        "TOOLS": _tools_short(measured),
        "SKILLS": skill_inline or "No generated skill catalog is available.",
        "CHECKPOINT_NOTES": "".join(f"\n- {line}" for line in checks),
        "GRAPH_VIEW_COMMAND": backend.graph_view_command(run_dir),
        "ROLLOUT_COMMAND": backend.rollout_command(run_dir, "graph"),
        "WORKERS_NOTE": backend.workers_note(),
        "DEVELOPMENT_POOL": pool_text(task, "development"),
        "DEVELOPMENT_EPISODE_BUDGET": str(evaluation.get("development_episode_budget", "unlimited")),
        "REPEATABLE": (determinism if determinism else
                       "The briefing does not say; check whether repeated runs reproduce. If they do, one run per "
                       "candidate settles the question and every score difference is caused by your edit."),
        "REPORT_RULES": " (and one line per demonstration rule in section 3)" if learn else "",
        "REPORT_STATE": _report_state(task),
        "REFERENCE_FILES": _bullets([f"`{name}`" for name in reference_files]),
    }


def build_prompt(task: Mapping[str, Any], mode: str, *, run_dir: Path, schema: Mapping[str, Any],
                 briefing_text: str | None, skill_inline: str, backend: Any,
                 seed: Mapping[str, Any] | None = None, measured: Mapping[str, Any] | None = None,
                 reference_files: list[str] | None = None, style: str = DEFAULT_STYLE) -> str:
    """The agent's prompt. Graph mode has two styles: `clean` (`prompts/graph.md`, five parts that point to the
    workspace's reference files) and `legacy` (`prompts/graph_legacy.md`, the task JSON, schema and briefing inline;
    the prompt the released initial privileged code was written with)."""
    if style not in STYLES:
        raise ValueError(f"unknown prompt style {style!r}; one of {', '.join(STYLES)}")
    if mode == "graph" and style == "clean":
        return reflow(resolve((TEMPLATES / "graph.md").read_text(), graph_values(
            task, run_dir=run_dir, measured=measured, briefing_text=briefing_text, skill_inline=skill_inline,
            backend=backend, seed=seed, reference_files=reference_files or ["task.json"])))
    run_text = str(run_dir.resolve())
    if briefing_text and len(briefing_text) > MAX_INLINE_BRIEFING:
        # Keep the prompt bounded on scenes with a lot of geometry; the whole briefing is
        # written next to it.
        briefing_text = (briefing_text[:MAX_INLINE_BRIEFING]
                         + f"\n\n(Truncated. Read the whole briefing at {run_text}/briefing.md and "
                           f"the machine-readable form at {run_text}/briefing.json.)\n")
    surface = policy_surface(task, mode, schema)
    notes = backend.runtime_notes(mode)
    values = {
        "RUN_DIR": run_text,
        "TASK_SPEC": as_json(task),
        "POLICY_SURFACE": surface,
        "STATE_SCHEMA": as_json(schema),
        "BRIEFING": briefing_text or NO_BRIEFING,
        "SKILL_CATALOG": skill_inline or "No generated skill catalog is available.",
        "RUNTIME_NOTES": f"\n\n{notes}" if notes else "",
        "ROLLOUT_COMMAND": backend.rollout_command(run_dir, mode),
        "WORKERS_NOTE": backend.workers_note(),
        "DEVELOPMENT_EPISODE_BUDGET": str(task["evaluation"].get("development_episode_budget", "unlimited")),
        "DEVELOPMENT_POOL": pool_text(task, "development"),
        "GRAPH_VIEW_COMMAND": backend.graph_view_command(run_dir),
        "POLICY_CONTRACT": policy_contract(backend.action_spec(), backend.code_form) if mode == "code" else "",
        "LEARNABILITY": learnability_section(task),
        "TASK_SECTIONS": task_sections(task),
        "SEED_GRAPH": legacy_seed_section(seed) if mode == "graph" else "",
        "SPEED": f"## Speed\n\n{speed_text(task)}\n\n" if speed_text(task) else "",
    }
    template = "graph_legacy.md" if mode == "graph" else f"{mode}.md"
    return resolve((TEMPLATES / template).read_text(), values)
