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

from sim_adapters import profiles
from sim_adapters.spec import pool_text, speed_text

TEMPLATES = Path(__file__).resolve().parent / "prompts"
MAX_INLINE_BRIEFING = 60000
PERCEPTION_ERROR_NOTE = (
    "Camera and robot-state observations carry errors similar to a real RGB-D setup "
    "(calibration, depth-sensor and robot-calibration error, different in every episode), "
    "so do not assume they are exact."
)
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


def render_skill_catalog(task: Mapping[str, Any], allowed: Any) -> tuple[str, str, dict[str, Path]]:
    """Rank active skill bundles against the task text.

    Returns the inline prompt excerpt, the full `skill_catalog.md`, and each listed
    skill's bundle directory (copied into the workspace). Discovery, not strategy
    selection: the agent still chooses what to build.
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


def seed_section(seed: Mapping[str, Any] | None) -> str:
    """The "Starting graph" paragraph of a workspace built with --seed-graph; empty otherwise."""
    if not seed:
        return ""
    return ("\n## Starting graph\n\n"
            "`workflow/` already holds a working graph: start from it, keep what works, and change what the task "
            "needs. " + (seed.get("note") or "").strip() + "\n")


def build_prompt(task: Mapping[str, Any], mode: str, *, run_dir: Path, schema: Mapping[str, Any],
                 briefing_text: str | None, skill_inline: str, backend: Any,
                 seed: Mapping[str, Any] | None = None) -> str:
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
        "SEED_GRAPH": seed_section(seed) if mode == "graph" else "",
        "SPEED": f"## Speed\n\n{speed_text(task)}\n\n" if speed_text(task) else "",
    }
    return resolve((TEMPLATES / f"{mode}.md").read_text(), values)
