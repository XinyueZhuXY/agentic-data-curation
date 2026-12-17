"""The observation profiles, and the static check that a graph keeps to its profile.

hybrid:     the policy gets the calibrated cameras and may also read simulator state (the default for authoring).
privileged: the policy may read simulator state.
vision:     the policy perceives through calibrated cameras only.

hybrid gives everything the other two give: the vision cameras and every read-only `sim.*` tool. Simulator tools
are read-only under every profile: a `sim.*` tool outside `READONLY_SIM_TOOLS` (reset, step, video, attach, ...) is
refused at the static check, when the connector is built, at call time and in the trace audit.

Skill registries: hybrid uses the vision registries followed by the privileged ones (`[skills] hybrid` overrides
that). A registry that only the privileged list names contributes its `CORE_PRIVILEGED_SKILLS` bundles; a bundle
whose name an earlier registry already uses is registered as `<name>-privileged` (see `hybrid_registries`), and a
graph written under the privileged profile has its plain skill names mapped to those when it runs under hybrid (see
`skill_aliases`). The `EXCLUDED_SKILLS` bundles (they need the cuRobo planner) are left out of every profile.

Which tools a profile allows is the backend's call (`Backend.tool_allowed`); this module holds what is the same for
every backend. The privileged tools every backend implements are specified in `sim_adapters/privileged_spec.py`.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import shutil
import tempfile
import typing
from pathlib import Path
from typing import Any, Callable, Mapping

from sim_adapters import site
from sim_adapters.privileged_spec import SPEC_TOOLS

# Some public skill scripts use the Python 3.11 spelling `typing.NotRequired`; make their
# type-only import work on 3.10 without editing the registry checkout.
if not hasattr(typing, "NotRequired"):
    from typing_extensions import NotRequired
    typing.NotRequired = NotRequired  # type: ignore[attr-defined]

PROFILES = ("hybrid", "privileged", "vision")
#: The profile a workspace, an authoring run or an improvement run uses when none is named.
DEFAULT_PROFILE = "hybrid"
#: The profile of a task file that records none (the released task files): what they ran under.
TASK_FILE_PROFILE = "privileged"
VISION_ALLOWED_SIM_TOOLS = frozenset({"sim.apply_policy_action"})
PRIVILEGED_SUFFIX = "-privileged"
HYBRID_NOTE = ("Your program may use both the cameras (vision tools) and the simulator's state (object poses and "
               "other `sim.*` tools); use whichever serves the task best.")


def profile_name(task: Mapping[str, Any]) -> str:
    raw = task.get("graph_profile", TASK_FILE_PROFILE)
    if isinstance(raw, Mapping):
        raw = raw.get("name") or TASK_FILE_PROFILE
    value = str(raw).lower()
    if value not in PROFILES:
        raise ValueError(f"unknown profile {value!r}")
    return value


def run_profile(recorded: str | None) -> str:
    """The profile privileged code runs under in a collection or a code check: `$GAP_GRAPH_PROFILE` when set
    (the improvement loop sets it, `hybrid` by default), else the profile the program records (`recorded`)."""
    value = (os.environ.get("GAP_GRAPH_PROFILE") or recorded or TASK_FILE_PROFILE).lower()
    if value not in PROFILES:
        raise ValueError(f"unknown profile {value!r}")
    return value


def is_vision(task: Mapping[str, Any]) -> bool:
    return profile_name(task) == "vision"


def is_hybrid(task: Mapping[str, Any]) -> bool:
    return profile_name(task) == "hybrid"


def uses_cameras(task: Mapping[str, Any]) -> bool:
    """vision and hybrid policies get the calibrated cameras."""
    return profile_name(task) in ("vision", "hybrid")


has_cameras = uses_cameras


# --- skill registries ------------------------------------------------------------

#: Bundles left out of every profile's registries: they need the cuRobo planner, which the backends do not provide.
EXCLUDED_SKILLS = ("grasping-short-axis", "grasping-with-planner", "registering-held-objects")
#: The bundles a privileged-only registry (one the vision list does not name, e.g. sim-privileged-skills)
#: contributes; they read the scene only through the tools of `sim_adapters/privileged_spec.py`.
CORE_PRIVILEGED_SKILLS = (
    "perceiving-objects", "perceiving-objects-oneshot", "perceiving-object-parts", "perceiving-next-item",
    "perceiving-functional-features", "verifying-conditions", "manipulating-articulations", "actuating-controls",
    "placing-on-support", "placing-in-container", "pushing-to-region",
)


def default_skill_registries(name: str) -> list[Path]:
    """The registries of a profile, as views without the bundles no profile loads (see the module docstring)."""
    if name not in PROFILES:
        raise ValueError(f"unknown profile {name!r}")
    if site.skill_registry_override():                  # $GAP_SKILL_REGISTRIES: every profile, as given
        return released_registries(site.skill_registries(name))
    vision = site.skill_registries("vision")
    if name == "vision":
        return released_registries(vision)
    if name == "hybrid":
        listed = site.skill_registries("hybrid")
        if listed:
            return released_registries(listed, vision)
        return hybrid_registries(vision, site.skill_registries("privileged"))
    return released_registries(site.skill_registries("privileged"), vision)


def bundle_names(registry: Path) -> set[str]:
    names: set[str] = set()
    for folder in ("skills", "tools", "policies"):
        root = Path(registry) / folder
        if root.is_dir():
            names.update(entry.name for entry in root.iterdir()
                         if entry.is_dir() and not entry.name.startswith("_") and (entry / "SKILL.md").is_file())
    return names


def _resolved(paths: list[Path]) -> set[Path]:
    return {Path(p).expanduser().resolve() for p in paths}


def _left_out(registry: Path, vision: list[Path]) -> list[str]:
    """The bundles of `registry` no profile loads: `EXCLUDED_SKILLS`, and in a privileged-only registry (one
    `vision` does not list) every bundle outside `CORE_PRIVILEGED_SKILLS`."""
    names = bundle_names(registry)
    left = names & set(EXCLUDED_SKILLS)
    if Path(registry).expanduser().resolve() not in _resolved(vision):
        left |= names - set(CORE_PRIVILEGED_SKILLS)
    return sorted(left)


def released_registries(paths: list[Path], vision: list[Path] | None = None) -> list[Path]:
    """Each registry as a view without the bundles no profile loads; `vision` (default: `paths`) tells which of
    them are privileged-only."""
    vision = list(paths) if vision is None else list(vision)
    return [registry_view(path, excluded=_left_out(path, vision)) for path in paths]


def hybrid_registries(vision: list[Path], privileged: list[Path]) -> list[Path]:
    """The vision registries, then the privileged ones (each registry once), without the bundles no profile loads.

    A privileged-only registry with a bundle whose name an earlier registry already uses is replaced by a view of it
    in which that bundle is named `<name>-privileged` (folder and SKILL.md `name`), so both versions are registered
    and neither shadows the other.
    """
    ordered: list[Path] = []
    for path in list(vision) + list(privileged):
        if Path(path).expanduser().resolve() not in _resolved(ordered):
            ordered.append(Path(path))
    vision_set = _resolved(vision)
    taken: set[str] = set()
    result: list[Path] = []
    for path in ordered:
        excluded = _left_out(path, vision)
        names = bundle_names(path) - set(excluded)
        clashes = sorted(names & taken) if Path(path).expanduser().resolve() not in vision_set else []
        result.append(registry_view(path, renamed=clashes, excluded=excluded))
        taken |= {f"{name}{PRIVILEGED_SUFFIX}" if name in clashes else name for name in names}
    return result


def registry_view(registry: Path, renamed: list[str] = (), excluded: list[str] = ()) -> Path:
    """`registry` itself, or a view of it without the `excluded` bundles and with each `renamed` bundle named
    `<name>-privileged`.

    The view lives under `skill_views/` next to the runs root and is built once per source state: every entry it
    keeps unchanged is a symlink into the source, and a renamed bundle is a copy. The source is not modified.
    """
    renamed, excluded = sorted(renamed), sorted(excluded)
    if not renamed and not excluded:
        return Path(registry)
    registry = Path(registry).expanduser().resolve()
    skip = {"__pycache__", ".git", ".pytest_cache"}
    digest = hashlib.sha256(json.dumps([str(registry), renamed, excluded,
                                        sorted(bundle_names(registry))]).encode())
    for name in renamed:                   # the copied bundles follow their source's content
        for file in sorted((registry / "skills" / name).rglob("*")):
            if file.is_file() and not skip & set(file.parts):
                stat = file.stat()
                digest.update(f"{file}:{stat.st_size}:{stat.st_mtime_ns}".encode())
    root = site.runs_root().parent / "skill_views"
    view = root / f"{registry.name}.{'hybrid' if renamed else 'released'}.{digest.hexdigest()[:12]}"
    if (view / ".complete").is_file():
        return view
    root.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{registry.name}.", dir=root))
    ignore = shutil.ignore_patterns(*skip, "*.pyc")
    for entry in registry.iterdir():
        if entry.name in skip:
            continue
        if entry.is_dir() and entry.name in ("skills", "tools", "policies"):
            (staging / entry.name).mkdir()
            for bundle in entry.iterdir():
                if bundle.name in skip or bundle.name in excluded:
                    continue
                if bundle.name in renamed:
                    target = staging / entry.name / f"{bundle.name}{PRIVILEGED_SUFFIX}"
                    shutil.copytree(bundle, target, ignore=ignore)
                    _rename_bundle(target, bundle.name, target.name)
                else:
                    (staging / entry.name / bundle.name).symlink_to(bundle)
        else:
            (staging / entry.name).symlink_to(entry)
    (staging / ".complete").write_text(json.dumps({"source": str(registry), "renamed": renamed,
                                                   "excluded": excluded}) + "\n")
    try:
        os.rename(staging, view)
    except OSError:                        # another process built the same view first
        shutil.rmtree(staging, ignore_errors=True)
    return view


def _rename_bundle(bundle: Path, old: str, new: str) -> None:
    """Point a copied bundle's own name (SKILL.md `name:`, its example subgraphs' `skill`) at `new`."""
    skill_md = bundle / "SKILL.md"
    lines = skill_md.read_text().splitlines(keepends=True)
    for index, line in enumerate(lines):
        if line.strip() == f"name: {old}":
            lines[index] = line.replace(f"name: {old}", f"name: {new}", 1)
            break
    skill_md.write_text("".join(lines))
    for example in bundle.rglob("*.json"):
        text = example.read_text()
        if f'"skill": "{old}"' in text:
            example.write_text(text.replace(f'"skill": "{old}"', f'"skill": "{new}"'))


# --- graphs written under the privileged profile, run under hybrid ---------------


def authored_profile(graph: Path) -> str | None:
    """The profile a graph was written under: `meta.graph_profile` in workflow.json, else the `graph_profile` of the
    workspace task.json beside the graph directory, else `privileged` when its own scripts or nodes call a sim.* tool
    the vision profile refuses; None otherwise."""
    graph = Path(graph)
    root = graph if graph.is_dir() else graph.parent
    workflow = _workflow_dict(graph)
    meta = (workflow.get("meta") or {}).get("graph_profile")
    if meta:
        return str(meta.get("name") if isinstance(meta, Mapping) else meta).lower()
    try:
        raw = json.loads((root.parent / "task.json").read_text()).get("graph_profile")
    except (OSError, ValueError, AttributeError):
        raw = None
    if raw:
        return str(raw.get("name") if isinstance(raw, Mapping) else raw).lower()
    if surface_violations(graph, vision_tool_allowed, "vision", escapes=False):
        return "privileged"
    return None


def skill_aliases(task: Mapping[str, Any], graph: Path, authored: str | None = None) -> dict[str, str]:
    """Under hybrid, for a graph written under the privileged profile: each subgraph skill name that the active
    registries also list as `<name>-privileged` -> that name. Empty otherwise."""
    if not is_hybrid(task) or (authored or authored_profile(graph)) != "privileged":
        return {}
    available: set[str] = set()
    for registry in skill_paths(task):
        available |= bundle_names(registry)
    aliases: dict[str, str] = {}
    for subgraph in (_workflow_dict(graph).get("subgraphs") or {}).values():
        skill = subgraph.get("skill") if isinstance(subgraph, Mapping) else None
        if skill and f"{skill}{PRIVILEGED_SUFFIX}" in available:
            aliases[str(skill)] = f"{skill}{PRIVILEGED_SUFFIX}"
    return aliases


def aliased_copy(graph: Path, aliases: Mapping[str, str], destination: Path) -> Path:
    """A copy of the workflow directory whose subgraph `skill` names follow `aliases`; the graph is not modified."""
    graph = Path(graph)
    source = graph if graph.is_dir() else graph.parent
    if destination.exists():
        shutil.rmtree(destination)
    shutil.copytree(source, destination, ignore=shutil.ignore_patterns("__pycache__"))
    path = destination / ("workflow.json" if graph.is_dir() else graph.name)
    workflow = json.loads(path.read_text())
    for subgraph in (workflow.get("subgraphs") or {}).values():
        if isinstance(subgraph, dict) and subgraph.get("skill") in aliases:
            subgraph["skill"] = aliases[subgraph["skill"]]
    path.write_text(json.dumps(workflow, indent=2) + "\n")
    return destination


# --- the task's profile -------------------------------------------------------------


def configure_task_profile(task: dict[str, Any], name: str,
                           registries: list[Path] | None = None) -> None:
    """Write the chosen profile into the task, with its skill registries pinned."""
    if name not in PROFILES:
        raise ValueError(f"unknown profile {name!r}")
    registries = [str(Path(path).resolve()) for path in
                  (default_skill_registries(name) if registries is None else registries)]
    if name in ("vision", "hybrid"):
        environment = task["environment"]
        task["graph_profile"] = {
            "name": name,
            "perception": "vision" if name == "vision" else "vision+simulator",
            "runtime_privileged": name == "hybrid",
            "debug_privileged": True,
            "cameras": list(environment.get("cameras") or ["agentview", "robot0_eye_in_hand"]),
            "camera_width": int(environment.get("camera_width", 512)),
            "camera_height": int(environment.get("camera_height", 512)),
            "skill_registries": registries,
        }
    else:
        task["graph_profile"] = {
            "name": "privileged",
            "perception": "simulator",
            "runtime_privileged": True,
            "debug_privileged": True,
            "skill_registries": registries,
        }


def cameras(task: Mapping[str, Any], fallback: str = "agentview") -> list[str]:
    profile = task.get("graph_profile") or {}
    values = profile.get("cameras") if isinstance(profile, Mapping) else None
    return [str(value) for value in (values or [fallback])]


def camera_size(task: Mapping[str, Any], width: int, height: int) -> tuple[int, int]:
    profile = task.get("graph_profile") or {}
    if not isinstance(profile, Mapping):
        return width, height
    return int(profile.get("camera_width", width)), int(profile.get("camera_height", height))


def skill_paths(task: Mapping[str, Any]) -> list[Path]:
    profile = task.get("graph_profile") or {}
    values = profile.get("skill_registries") if isinstance(profile, Mapping) else None
    return [Path(value).expanduser().resolve() for value in (values or [])]


# --- tool rules ----------------------------------------------------------------------

#: The simulator tools a privileged or hybrid program may call: the shared privileged tool set every backend
#: implements (`privileged_spec.SPEC_TOOLS`), the policy action the vision profile also has, and the other
#: read-only tools some connectors register. Every other `sim.*` tool (reset, step, video, scene edits, goal
#: cursors, suite tools) changes the simulator or the episode and is refused under every profile.
READONLY_SIM_TOOLS = SPEC_TOOLS | VISION_ALLOWED_SIM_TOOLS | frozenset({
    # GaP's privileged scene tools (robosuite family, ManiSkill)
    "sim.list_entities", "sim.resolve_entity", "sim.get_contacts", "sim.get_task_flags", "sim.relative_pose",
    "sim.describe_condition", "sim.check_success",
    # RoboTwin, SimScale, RoboSimStudio connectors
    "sim.get_object_joints",
    # RoboSimStudio's connector (RoboSimStudio backend)
    "sim.list_regions", "sim.get_region_obb", "sim.get_particle_state", "sim.get_rgbd", "sim.get_collision_world",
    "sim.get_object_bounds", "sim.check_grasp", "sim.get_states", "sim.query", "sim.list_relations",
    "sim.clearance", "sim.grasp_candidates", "sim.get_fixture_layout",
    # the connectors of benchmarks/gap_common
    "sim.get_scene_state", "sim.get_microwave",
})


def readonly_tool_allowed(name: str) -> bool:
    """privileged and hybrid: every non-sim tool, and the read-only sim.* tools."""
    return not name.startswith("sim.") or name in READONLY_SIM_TOOLS


def vision_tool_allowed(name: str) -> bool:
    return not name.startswith("sim.") or name in VISION_ALLOWED_SIM_TOOLS


def profile_tool_allowed(profile: str) -> Callable[[str], bool]:
    """The generic tool rule of a profile (a backend may narrow the vision rule)."""
    return vision_tool_allowed if profile == "vision" else readonly_tool_allowed


def vision_state_schema(task: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "read_only": True,
        "profile": "vision",
        "frame": "robot-base / connector-world",
        "cameras": {
            name: {
                "images.rgb": "uint8 [H,W,3]",
                "images.depth": "metric float32 [H,W]",
                "intrinsics": "float64 [3,3] pinhole matrix",
                "pose": "[x,y,z,qw,qx,qy,qz] camera pose",
                "pose_mat": "float64 [4,4] camera pose",
            }
            for name in cameras(task)
        },
        "robot": {
            "robot_joint_pos_0": "arm joints plus normalized gripper opening",
            "robot_cartesian_pos_0": "public TCP pose plus gripper opening",
        },
        "runtime_rule": (
            "Every task-relevant object or fixture pose must originate from camera data. "
            "Privileged simulator state is evaluator-only and is not a policy input."
        ),
    }


def hybrid_state_schema(vision_schema: Mapping[str, Any], simulator_schema: Mapping[str, Any]) -> dict[str, Any]:
    """The hybrid observation schema: the vision schema (without its camera-only rule) plus the privileged state
    schema under `simulator_state`."""
    schema = {key: value for key, value in vision_schema.items() if key != "runtime_rule"}
    schema["profile"] = "hybrid"
    schema["simulator_state"] = dict(simulator_schema)
    return schema


def hybrid_briefing(briefing: dict[str, Any] | None) -> dict[str, Any] | None:
    """A measured briefing for the hybrid profile: lines that only state the vision profile's prohibitions are left
    out."""
    if not briefing:
        return briefing
    result = dict(briefing)
    runtime = result.get("graph_runtime")
    if isinstance(runtime, Mapping) and isinstance(runtime.get("pose_contract"), list):
        result["graph_runtime"] = {**runtime, "pose_contract": [
            line for line in runtime["pose_contract"]
            if not (isinstance(line, str) and line.startswith("Forbidden in the vision profile"))]}
    return result


def filter_connector_tools(connector: Any, allowed: Callable[[str], bool]) -> list[str]:
    """Remove every tool `allowed` refuses from a live GaP connector, in place."""
    registry = connector.tool_registry
    removed: list[str] = []
    for name in list(registry._tools):
        if allowed(name):
            continue
        removed.append(name)
        registry._tools.pop(name, None)
        registry.python_adapter._callables.pop(name, None)
        registry.python_adapter._requires_ctx.pop(name, None)
        rpc = getattr(registry, "rpc_adapter", None)
        if rpc is not None:
            rpc._clients.pop(name, None)
    return sorted(removed)


def install_call_guard(profile: str, allowed: Callable[[str], bool] | None = None, marker: str = "_profile_guard"
                       ) -> None:
    """Refuse, at call time, every tool the profile's rule (`allowed`, default `profile_tool_allowed(profile)`)
    refuses, in this process (skill bundles may register tools after the connector is built)."""
    rule = allowed or profile_tool_allowed(profile)
    from gap_core.tools import _registry

    original = _registry.ToolRegistry.invoke
    if getattr(original, marker, False):
        return

    def invoke(self: Any, name: str, ctx: Any | None = None, **kwargs: Any) -> Any:
        if not rule(name):
            raise PermissionError(f"tool {name!r} is forbidden by the {profile} profile of this run")
        return original(self, name, ctx, **kwargs)

    setattr(invoke, marker, True)
    _registry.ToolRegistry.invoke = invoke


# --- static surface check ---------------------------------------------------


def _workflow_dict(graph: Path) -> dict[str, Any]:
    path = graph / "workflow.json" if graph.is_dir() else graph
    return json.loads(path.read_text())


def _node_tools(workflow: Mapping[str, Any]) -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []

    def visit(nodes: Mapping[str, Any], scope: str) -> None:
        for node_name, node in (nodes or {}).items():
            if not isinstance(node, Mapping):
                continue
            if node.get("tool"):
                found.append((str(node["tool"]), f"{scope}.{node_name}"))
            for index, step in enumerate(node.get("recovery") or []):
                if isinstance(step, Mapping) and step.get("tool"):
                    found.append((str(step["tool"]), f"{scope}.{node_name}.recovery[{index}]"))

    visit(workflow.get("nodes") or {}, "nodes")
    for subgraph_name, subgraph in (workflow.get("subgraphs") or {}).items():
        if isinstance(subgraph, Mapping):
            visit(subgraph.get("nodes") or {}, f"subgraphs.{subgraph_name}.nodes")
    return found


def _script_calls(path: Path) -> tuple[set[str], list[int]]:
    try:
        tree = ast.parse(path.read_text())
    except (OSError, SyntaxError):
        return set(), [0]
    literals: set[str] = set()
    dynamic: list[int] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        if node.func.attr not in {"tool", "tool_call"}:
            continue
        first = node.args[0] if node.args else None
        if isinstance(first, ast.Constant) and isinstance(first.value, str):
            literals.add(first.value)
        else:
            dynamic.append(int(getattr(node, "lineno", 0)))
    return literals, dynamic


#: Modules a vision program's scripts may not import: the simulators (a handle on the live scene), this harness, and
#: the interpreter introspection that could reach the connector's objects.
VISION_FORBIDDEN_IMPORTS = frozenset({
    "mujoco", "robosuite", "mimicgen", "robosuite_task_zoo", "libero", "dm_control", "sapien", "mani_skill",
    "isaacsim", "isaaclab", "omni", "pxr", "envs", "sim_adapters", "gc", "ctypes", "inspect",
    # the simulators and benchmark code of this repository's other backends
    "robocasa", "dexmimicgen", "gymnasium_robotics", "aloha_sim", "yam_env", "rt_common", "newton", "warp",
    "robosimstudio", "robosimstudio_bench", "benchmarks",
})
#: Attribute names a vision program's scripts may use although they start with an underscore.
_PUBLIC_DUNDERS = frozenset({"__name__", "__doc__"})


def script_escapes(path: Path) -> list[str]:
    """Ways a script could reach simulator state without a tool call: importing a simulator, this harness or
    interpreter introspection, and private attributes (`ctx._tool_registry`, `fn.__self__`, ...), also through
    `getattr` with a literal name. A static guard for the vision profile, not a sandbox."""
    try:
        tree = ast.parse(path.read_text())
    except (OSError, SyntaxError):
        return []
    # a helper module of the program itself (a sibling script) is scanned on its own; its private names are allowed
    siblings = {child.stem for child in path.parent.glob("*.py")} | {
        child.name for child in path.parent.iterdir() if child.is_dir() and (child / "__init__.py").is_file()}
    local = {alias.asname or alias.name for node in ast.walk(tree) if isinstance(node, ast.Import)
             for alias in node.names if alias.name in siblings}
    found: list[str] = []
    for node in ast.walk(tree):
        line = int(getattr(node, "lineno", 0))
        names: list[str] = []
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            names = [node.module]
        for name in names:
            if name.split(".")[0] in VISION_FORBIDDEN_IMPORTS:
                found.append(f"{line}: import of {name!r}")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "__import__":
            found.append(f"{line}: __import__ call")
        attr = None
        if isinstance(node, ast.Attribute) and not (isinstance(node.value, ast.Name) and node.value.id in local):
            attr = node.attr
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
              and node.func.id in {"getattr", "setattr", "hasattr", "delattr"} and len(node.args) > 1
              and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str)):
            attr = node.args[1].value
        if attr and attr.startswith("_") and attr not in _PUBLIC_DUNDERS:
            found.append(f"{line}: private attribute {attr!r}")
    return found


def surface_violations(graph: Path, allowed: Callable[[str], bool], profile: str,
                       registry: Any | None = None, escapes: bool = True) -> list[str]:
    """Every tool a workflow names that `allowed` refuses, plus dynamic tool calls; under vision (with `escapes`)
    also every `script_escapes` finding.

    Every script under `scripts/` is scanned, referenced or not: a node can be pointed
    at any of them later, and an unreferenced one is still in the artifact.
    """
    def kind(name: str) -> str:
        return "privileged" if name.startswith("sim.") else "camera"

    workflow = _workflow_dict(graph)
    violations = [
        f"{where}: {kind(name)} tool {name!r} is forbidden by the {profile} profile"
        for name, where in _node_tools(workflow) if not allowed(name)
    ]
    root = graph if graph.is_dir() else graph.parent
    for path in sorted((root / "scripts").rglob("*.py")) if (root / "scripts").is_dir() else []:
        literals, dynamic = _script_calls(path)
        violations.extend(
            f"{path.relative_to(root)}: {kind(name)} tool {name!r} is forbidden by the {profile} profile"
            for name in sorted(literals) if not allowed(name))
        violations.extend(
            f"{path.relative_to(root)}:{line}: dynamic ctx.tool call is forbidden by the {profile} profile"
            for line in dynamic)
        if profile == "vision" and escapes:
            violations.extend(f"{path.relative_to(root)}:{where} is forbidden by the vision profile (a program "
                              "sees only cameras and proprioception)" for where in script_escapes(path))
    if registry is not None:
        for subgraph_name, subgraph in (workflow.get("subgraphs") or {}).items():
            skill = subgraph.get("skill") if isinstance(subgraph, Mapping) else None
            if not skill or skill == "generic":
                continue
            try:
                info = registry.get(str(skill))
            except KeyError:
                continue
            denied = sorted(name for name in (info.meta.allowed_tools or []) if not allowed(name))
            if denied:
                violations.append(f"subgraphs.{subgraph_name}: skill {skill!r} requires tools the "
                                  f"{profile} profile forbids: {denied}")
    return violations
