"""Build one agent workspace in a single pass.

Everything an agent needs is written here, once: the task with its own ledger, the
prompt, the measured briefing, the state schema, local skill copies, helper scripts,
the manifest and the isolation rules. Nothing patches the result afterwards.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

from sim_adapters import briefing as briefing_md
from sim_adapters import isolation, profiles, prompt, site
from sim_adapters.backends.base import load_backend
from sim_adapters.spec import acceptance_threshold, load_task_spec, pool_text, speed_text

SKILL_IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", ".venv")

#: Workspace files the graph prompt points to, in the order it lists the ones present.
REFERENCE_FILES = ("task.json", "briefing.md", "briefing.json", "state_schema.json", "debug_state_schema.json",
                   "tools.md", "skill_catalog.md", "skills/", "randomization.md", "graph_task.md",
                   "policy_surface.json", "README.md")


def _write(path: Path, text: str, executable: bool = False) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    if executable:
        path.chmod(0o755)
    return hashlib.sha256(text.encode()).hexdigest()


def helper_scripts(backend: Any, workspace: Path, mode: str) -> dict[str, str]:
    """rollout_dev.sh, rollout_final.sh and validate.sh for both modes; show_graph/check_tools for graphs."""
    flag, artifact = ("--graph", "workflow") if mode == "graph" else ("--policy", "policy.py")
    python = site.python()
    rollout = f"""#!/usr/bin/env bash
# ./rollout_dev.sh [N] [extra rollout.py args...]   (default: 2 development episodes)
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
N="${{1:-2}}"
shift || true
{backend.rollout_env()}
cd {site.REPO_ROOT}
exec {python} -m sim_adapters.rollout \\
  --task "$ROOT/task.json" \\
  {flag} "$ROOT/{artifact}" \\
  --split development \\
  --num-trials "$N" \\
  --workers {backend.default_dev_workers()} \\
  --output "$ROOT/development.json" "$@"
"""
    validate = f"""#!/usr/bin/env bash
# ./validate.sh   -- static checks only; spends no episode
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
{backend.rollout_env()}
cd {site.REPO_ROOT}
exec {python} -m sim_adapters.rollout --task "$ROOT/task.json" {flag} "$ROOT/{artifact}" --check
"""
    # The agent may not read the repo, so a typed `cd <repo> && ... --split final` is refused; this runs it.
    final = f"""#!/usr/bin/env bash
# ./rollout_final.sh [extra rollout.py args...]   -- the whole final split, once
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
[ ! -e "$ROOT/final.json" ] || {{ echo "$ROOT/final.json exists: the held-out split runs once per workspace" >&2; exit 1; }}
{backend.rollout_env()}
cd {site.REPO_ROOT}
exec {python} -m sim_adapters.rollout \\
  --task "$ROOT/task.json" \\
  {flag} "$ROOT/{artifact}" \\
  --split final \\
  --workers {backend.default_dev_workers()} \\
  --output "$ROOT/final.json" "$@"
"""
    scripts = {"rollout_dev.sh": rollout, "rollout_final.sh": final, "validate.sh": validate}
    if mode == "graph":
        scripts.update(backend.helper_scripts(workspace))
    return scripts


def readme(task: dict[str, Any], mode: str, workspace: Path, seeded: bool = False) -> str:
    evaluation = task["evaluation"]
    development, final = evaluation["splits"]["development"], evaluation["splits"]["final"]
    profile = profiles.profile_name(task)
    artifact = "workflow/" if mode == "graph" else "policy.py"
    kind = "GAP graph" if mode == "graph" else "code policy"
    commands = (["./validate.sh", "./show_graph.sh", "./check_tools.sh"] if mode == "graph"
                else ["./validate.sh"])
    return f"""# {workspace.name} — {profile} {kind} workspace

An isolated authoring packet for one {kind} for `{task["id"]}`:
{task.get("language_description") or task["goal"]}

- Read `prompt.md` first. Everything you need is in this folder.
- Author only `{artifact}`.
- Profile: {profile}.
- Success: the environment's native success predicate. Acceptance: success rate
  {evaluation["comparator"]} {evaluation["acceptance_success_rate"]:.0%} on the full development split, seeds
  {pool_text(task, "development")}, horizon {development["horizon"]} control steps. The final split is
  {final["num_trials"]} seeds, run once; it passes at {evaluation["comparator"]} {acceptance_threshold(task, "final"):.0%}.
{f"- Speed: {speed_text(task)}{chr(10)}" if speed_text(task) else ""}- Development budget: {evaluation.get("development_episode_budget", "unlimited")} episodes
  (ledger under `budget.ledger` in every report).

Commands:

```bash
{chr(10).join(commands)}
./rollout_dev.sh        # 2 development episodes
./rollout_dev.sh 10     # 10 development episodes
./rollout_final.sh      # the final split, once, when done
```

""" + (f"""`workflow/` starts from a provided graph (see "Starting graph" in `prompt.md`). The directory
contains no rollout report, trace, video, or result artifact.
""" if seeded else f"""The directory intentionally contains no prior {kind}, rollout report, trace, video, or
result artifact.
""")


def build_workspace(task_path: Path, output: Path, *, mode: str, profile: str,
                    perception: str | None = None, briefing_seeds: int = 64,
                    determinism_seeds: int = 3, isolate: bool = True,
                    seed_graph: Path | None = None, seed_note: str = "",
                    prompt_style: str = prompt.DEFAULT_STYLE) -> Path:
    """Write one complete workspace at `output` (which must not exist). With `seed_graph` (graph mode), the
    workflow starts as a copy of that graph (`workflow.json` + `scripts/`) and the prompt says so. `prompt_style`
    picks the graph prompt (`prompt.STYLES`: `clean`, the default, or `legacy`)."""
    if prompt_style not in prompt.STYLES:
        raise ValueError(f"unknown prompt style {prompt_style!r}; one of {', '.join(prompt.STYLES)}")
    clean = mode == "graph" and prompt_style == "clean"
    if seed_graph is not None and mode != "graph":
        raise ValueError("--seed-graph needs --mode graph")
    if output.exists():
        raise FileExistsError(f"{output} already exists")
    task = load_task_spec(task_path)
    if perception:
        if profile not in ("vision", "hybrid"):
            raise ValueError("--perception needs a camera profile (vision or hybrid)")
        task["environment"]["perception_perturbation"] = perception
    task["evaluation"]["budget_ledger"] = str(site.runs_root() / output.name / "budget.json")
    profiles.configure_task_profile(task, profile, load_backend(task).skill_registries(profile))
    backend = load_backend(task)
    if perception:
        backend.parse_perception(perception)  # refuse an unknown preset before measuring anything

    schema, measured = backend.inspect(briefing_seeds=briefing_seeds, determinism_seeds=determinism_seeds)
    measured = backend.agent_briefing(measured)
    if profiles.is_hybrid(task):
        measured = profiles.hybrid_briefing(measured)
    if measured and mode == "code":
        measured.pop("graph_runtime", None)  # GaP tool contract; a code policy never calls it
    briefing_text = briefing_md.render(measured) if measured else None
    vision = profiles.is_vision(task)
    visible_schema = backend.vision_state_schema() if vision else schema
    if profiles.is_hybrid(task):   # the vision schema plus the privileged state schema
        visible_schema = profiles.hybrid_state_schema(backend.vision_state_schema(), schema)
    skill_inline, skill_catalog, bundles = prompt.render_skill_catalog(task, backend.tool_allowed(),
                                                                       names_only=clean)
    seed = {"note": seed_note} if seed_graph else None
    if not clean:   # the clean graph prompt is assembled once the reference files it names are written
        prompt_text = prompt.build_prompt(task, mode, run_dir=output, schema=visible_schema,
                                          briefing_text=briefing_text, skill_inline=skill_inline,
                                          backend=backend, seed=seed, style=prompt_style)

    output.mkdir(parents=True)
    manifest: dict[str, Any] = {
        "schema_version": "agent2policy-run/1",
        "builder": "sim_adapters",
        "mode": mode,
        "graph_profile": task["graph_profile"],
        "prompt_style": prompt_style if mode == "graph" else None,
        "briefing": bool(measured),
        "task_sha256": _write(output / "task.json", prompt.as_json(task) + "\n"),
        "state_schema_sha256": _write(output / "state_schema.json", prompt.as_json(visible_schema) + "\n"),
        "skill_catalog_sha256": _write(output / "skill_catalog.md", skill_catalog),
    }
    if vision:
        _write(output / "debug_state_schema.json", prompt.as_json(schema) + "\n")
    if measured:
        manifest["briefing_sha256"] = _write(output / "briefing.json", json.dumps(measured, indent=2) + "\n")
        _write(output / "briefing.md", briefing_text)
        manifest["deterministic_evaluation"] = (measured.get("determinism") or {}).get("deterministic")
    else:
        _write(output / "briefing.md", "No measured simulator briefing was generated for this run.\n")
    for name, source in bundles.items():
        if source.is_dir():
            shutil.copytree(source, output / "skills" / name, ignore=SKILL_IGNORE)
    if mode == "graph":
        manifest["graph_task_sha256"] = _write(
            output / "graph_task.md", prompt.graph_task_context(task, visible_schema, briefing_text))
        manifest["policy_surface_sha256"] = _write(
            output / "policy_surface.json", prompt.as_json(backend.policy_surface()) + "\n")
        if clean:
            manifest["tools_sha256"] = _write(output / "tools.md",
                                              prompt.tools_reference(measured, backend.policy_surface()))
    else:
        shutil.copy2(Path(__file__).resolve().parent / "policy_utils.py", output / "policy_utils.py")
    for name, text in helper_scripts(backend, output, mode).items():
        _write(output / name, text, executable=name.endswith(".sh"))
    if hasattr(backend, "write_extra"):
        manifest["extra_files"] = backend.write_extra(output)
    if seed_graph is not None:
        seed_graph = Path(seed_graph).resolve()
        shutil.copytree(seed_graph, output / "workflow", ignore=SKILL_IGNORE)
        manifest["seed_graph"] = {"source": str(seed_graph), "workflow_sha256": hashlib.sha256(
            (seed_graph / "workflow.json").read_bytes()).hexdigest()}
    _write(output / "README.md", readme(task, mode, output, seeded=seed_graph is not None))
    if clean:
        reference = [name for name in REFERENCE_FILES if (output / name.rstrip("/")).exists()]
        prompt_text = prompt.build_prompt(task, mode, run_dir=output, schema=visible_schema,
                                          briefing_text=briefing_text, skill_inline=skill_inline, backend=backend,
                                          seed=seed, measured=measured, reference_files=reference)
    manifest["prompt_sha256"] = _write(output / "prompt.md", prompt_text)
    _write(output / "manifest.json", json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    if isolate:
        isolation.write_settings(output)
    return output
