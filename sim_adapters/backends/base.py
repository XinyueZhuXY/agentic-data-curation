"""The one interface between the generic harness and a simulator family.

The workspace builder and the evaluator talk to a `Backend` and never ask which
simulator it is. A backend supplies three things:

- what the agent is told: the state schema, the measured briefing, runtime notes, the
  action spec (code agents), the tool surface and its helper scripts;
- how episodes run: `run_episodes(kind, artifact, seeds, config, record)` for both
  graph and code artifacts;
- how a graph is validated before any episode is spent.

`InProcessBackend` is for simulators importable by the harness interpreter (robosuite,
MimicGen, LIBERO, ManiSkill3). `SubprocessBackend` is for simulators that
run under another interpreter (RoboTwin 2.0, ALOHA sim, SimScale, RoboSimStudio); its shared
runner lives in `sim_adapters.episodes`.
"""

from __future__ import annotations

import importlib
import random
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable, Mapping

from sim_adapters import profiles, site

Record = Callable[[Mapping[str, Any]], None]


class Backend(ABC):
    #: True when the harness interpreter can import the simulator.
    in_process: bool = True

    def __init__(self, task: Mapping[str, Any]):
        self.task = task

    # --- profile ---------------------------------------------------------------

    @property
    def profile(self) -> str:
        return profiles.profile_name(self.task)

    def skill_registries(self, profile: str) -> list[Path]:
        return profiles.default_skill_registries(profile)

    def vision_sim_tools(self) -> frozenset[str]:
        """The sim.* tools a vision graph may still call (a backend may withhold all of them)."""
        return profiles.VISION_ALLOWED_SIM_TOOLS

    def tool_allowed(self) -> Callable[[str], bool] | None:
        """The predicate every tool a graph names is held to. privileged and hybrid: the read-only
        simulator tools (`profiles.READONLY_SIM_TOOLS`); vision: the camera rule."""
        if self.profile != "vision":
            return profiles.readonly_tool_allowed
        sim_tools = self.vision_sim_tools()
        if sim_tools == profiles.VISION_ALLOWED_SIM_TOOLS:
            return profiles.vision_tool_allowed
        return lambda name: not name.startswith("sim.") or name in sim_tools

    def policy_surface(self) -> dict[str, Any]:
        vision = self.profile == "vision"
        hybrid = self.profile == "hybrid"
        return {
            "schema_version": "agent2policy-policy-surface/1",
            "profile": self.profile,
            "perception_source": "camera" if vision else ("camera+simulator" if hybrid else "simulator"),
            "runtime_privileged": not vision,
            "debug_privileged": True,
            "cameras": profiles.cameras(self.task) if (vision or hybrid) else [],
            "skill_registries": [str(path) for path in profiles.skill_paths(self.task)],
            "allowed_sim_tools": sorted(self.vision_sim_tools()) if vision else sorted(profiles.READONLY_SIM_TOOLS),
            "forbidden_runtime_rule": (
                "all sim.* except explicit allowed_sim_tools; dynamic ctx.tool calls are rejected"
                if vision else "sim.* tools that change the simulator (only allowed_sim_tools, which read it); "
                               "dynamic ctx.tool calls are rejected"),
        }

    # --- what the agent is told --------------------------------------------------

    @abstractmethod
    def inspect(self, *, briefing_seeds: int, determinism_seeds: int
                ) -> tuple[Mapping[str, Any], dict[str, Any] | None]:
        """Measure the task once: (privileged state schema, briefing dict or None)."""

    def vision_state_schema(self) -> dict[str, Any]:
        return profiles.vision_state_schema(self.task)

    def agent_briefing(self, briefing: dict[str, Any] | None) -> dict[str, Any] | None:
        """Last edit to the briefing before the agent sees it (profile-specific notes)."""
        return briefing

    def runtime_notes(self, mode: str) -> str:
        """Prose about this runtime that the prompt's generic text cannot say."""
        return ""

    @abstractmethod
    def action_spec(self) -> Mapping[str, Any]:
        """The action a code policy returns from `act` (step-form backends)."""

    #: "step": `Policy.act(observation, state) -> action` each control step.
    #: "tools": `Policy.run(tools)` drives the robot through the backend's GaP tools.
    code_form = "step"

    def check_code_policy(self, path: Path) -> None:
        """Refuse a policy.py that does not have this backend's code form."""
        from sim_adapters.code_policy import load_code_policy
        load_code_policy(path, self.code_form)

    def default_workers(self) -> int:
        """Workers in the prompt's full-sweep rollout command."""
        return 8

    def default_dev_workers(self) -> int:
        """Workers `rollout_dev.sh` uses for its small looks."""
        return 1

    def rollout_env(self) -> str:
        """Shell lines exported before a rollout (e.g. the MuJoCo GL backend)."""
        return ""

    def rollout_command(self, workspace: Path, mode: str) -> str:
        flag, artifact = ("--graph", "workflow") if mode == "graph" else ("--policy", "policy.py")
        return (f"cd {site.REPO_ROOT} && {site.python()} -m sim_adapters.rollout \\\n"
                f"  --task {workspace}/task.json {flag} {workspace}/{artifact} --split development \\\n"
                f"  --workers {self.default_workers()} --output {workspace}/development.json")

    def workers_note(self) -> str:
        """A bullet about choosing --workers, when the backend's cost per episode needs one."""
        return ""

    def helper_scripts(self, workspace: Path) -> dict[str, str]:
        """`show_graph.sh` and `check_tools.sh` for graph workspaces."""
        python = site.python()
        return {
            "show_graph.sh": f"""#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
[ -f "$ROOT/workflow/workflow.json" ] || {{ echo "no graph yet: write $ROOT/workflow/workflow.json" >&2; exit 1; }}
{python} - "$ROOT" <<'PY'
import sys
from gap.viz import to_text
print(to_text(sys.argv[1] + "/workflow"))
PY
""",
            "check_tools.sh": f"""#!/usr/bin/env bash
set -euo pipefail
exec {python.parent / "gap"} check
""",
        }

    def graph_view_command(self, workspace: Path) -> str:
        return f"{workspace}/show_graph.sh"

    # --- running -------------------------------------------------------------------

    @abstractmethod
    def run_episodes(self, kind: str, artifact: Path, seeds: list[int], config: Mapping[str, Any],
                     record: Record) -> list[dict[str, Any]]:
        """Run every seed and return one trial record per seed (see sim_adapters.episodes)."""

    def graph_preflight(self, graph: Path) -> dict[str, Any]:
        """Full GaP validation (SK1-SK4) plus the profile's tool surface, before any episode."""
        from gap.runtime.validate import validate_workflow
        from gap.runtime.workflow import load_workflow
        from gap.skills import load_registry_set, resolve_registries

        path = graph / "workflow.json" if graph.is_dir() else graph
        workflow = load_workflow(path)
        registry_set = resolve_registries(profiles.skill_paths(self.task) or None)
        skill_registry = load_registry_set(registry_set) if registry_set else None
        rows = [{"severity": issue.severity, "location": issue.node_id, "message": issue.message}
                for issue in validate_workflow(workflow, skill_registry=skill_registry)]
        allowed = self.tool_allowed()
        if allowed is not None:
            rows.extend({"severity": "error", "location": f"{self.profile}_surface", "message": message}
                        for message in profiles.surface_violations(graph, allowed, self.profile,
                                                                   skill_registry))
        return {"errors": [row for row in rows if row["severity"] == "error"],
                "warnings": [row for row in rows if row["severity"] != "error"]}

    #: The benchmark leaves out some start scenes: their trial is {"seed", "excluded"} and the next scene is run instead.
    replaces_scenes = False

    #: Robot-side or frame capabilities a perception preset may need (see sim_adapters.perturb).
    perception_support: frozenset[str] = frozenset()

    def parse_perception(self, spec: Any) -> dict[str, Any]:
        """A perception preset (name, TOML path or parsed) -> its definition; {} for none."""
        from sim_adapters.perturb import parse_profile
        return parse_profile(spec, self.perception_support)


class InProcessBackend(Backend):
    """A simulator the harness interpreter imports and steps itself."""

    @abstractmethod
    def make_env(self, *, render: bool, camera: str, width: int, height: int, render_gpu: int) -> Any:
        """Create one simulator environment."""

    @abstractmethod
    def state(self, env: Any, observation: Mapping[str, Any], timestep: int) -> Mapping[str, Any]:
        """The complete read-only privileged state."""

    @abstractmethod
    def success(self, env: Any) -> bool:
        """The native success predicate."""

    @abstractmethod
    def state_schema(self, env: Any | None = None) -> Mapping[str, Any]:
        """State keys and, when env is given, exact simulator names."""

    @abstractmethod
    def run_one(self, env: Any, kind: str, artifact: Any, seed: int, config: Mapping[str, Any]
                ) -> dict[str, Any]:
        """One episode of a graph (artifact = workflow path) or code policy (artifact = Policy class)."""

    def reset(self, env: Any, seed: int | None = None) -> Mapping[str, Any]:
        import numpy as np

        if seed is not None:
            np.random.seed(seed)
            random.seed(seed)
            seed_env = getattr(env, "seed", None)
            if callable(seed_env):
                seed_env(seed)
        return env.reset()

    def inspect(self, *, briefing_seeds: int, determinism_seeds: int
                ) -> tuple[Mapping[str, Any], dict[str, Any] | None]:
        env = self.make_env(render=False, camera="agentview", width=64, height=64, render_gpu=site.gpus()[0])
        try:
            self.reset(env, int(self.task["evaluation"]["splits"]["development"]["seed_start"]))
            schema = self.state_schema(env)
            briefing = self.measure(env, briefing_seeds, determinism_seeds) if briefing_seeds > 0 else None
            return schema, briefing
        finally:
            env.close()

    def measure(self, env: Any, briefing_seeds: int, determinism_seeds: int) -> dict[str, Any] | None:
        """The measured briefing; backends without one return None."""
        return None

    def run_episodes(self, kind: str, artifact: Path, seeds: list[int], config: Mapping[str, Any],
                     record: Record) -> list[dict[str, Any]]:
        from sim_adapters.episodes import run_in_process
        return run_in_process(self.task, kind, artifact, seeds, config, record)


class SubprocessBackend(Backend):
    """A simulator that runs under another interpreter; every touch is a subprocess."""

    in_process = False


def load_backend(task: Mapping[str, Any]) -> Backend:
    """Instantiate `environment.adapter` ("package.module:Class")."""
    site.install_sys_path()
    target = task["environment"]["adapter"]
    try:
        module_name, class_name = target.split(":", 1)
        backend_type = getattr(importlib.import_module(module_name), class_name)
    except (ValueError, ImportError, AttributeError) as error:
        raise RuntimeError(f"cannot load backend {target!r}: {error}") from error
    backend = backend_type(task)
    if not isinstance(backend, Backend):
        raise TypeError(f"{target} must subclass sim_adapters.backends.base.Backend")
    return backend
