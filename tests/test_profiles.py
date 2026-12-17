"""The observation profiles: hybrid is a superset of vision and privileged; simulator tools are read-only."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sim_adapters import profiles, site  # noqa: E402

WRITERS = ["sim.attach", "sim.detach", "sim.next_goal", "sim.skip_goal", "sim.reset", "sim.step", "sim.save_video",
           "sim.enable_video", "sim.some_suite_tool"]


@pytest.fixture()
def settings(tmp_path, monkeypatch):
    """A settings file with a vision registry (open) and a privileged-only one (priv)."""
    def make(**registries):
        lines = [f'[paths]\nruns = "{tmp_path / "runs"}"', "[skills]"]
        lines += [f"{k} = {json.dumps([str(p) for p in v])}" for k, v in registries.items()]
        path = tmp_path / "sim_adapters.toml"
        path.write_text("\n".join(lines) + "\n")
        monkeypatch.setenv("SIM_ADAPTERS_SITE", str(path))
        monkeypatch.delenv("GAP_SKILL_REGISTRIES", raising=False)
        site.settings.cache_clear()
    yield make
    site.settings.cache_clear()


def _task(profile=None, cameras=("cam",)):
    task = {"id": "t", "environment": {"cameras": list(cameras)}}
    if profile is not None:
        profiles.configure_task_profile(task, profile, [])
    return task


def _registry(root, *names):
    for name in names:
        bundle = root / "skills" / name
        (bundle / "examples").mkdir(parents=True)
        (bundle / "SKILL.md").write_text(f"---\nname: {name}\ndescription: d\n---\n")
        (bundle / "examples" / "canonical_subgraph.json").write_text(json.dumps({"skill": name}))
    return root


def test_profiles_and_defaults():
    assert set(profiles.PROFILES) == {"hybrid", "privileged", "vision"}
    assert profiles.DEFAULT_PROFILE == "hybrid"
    assert profiles.profile_name({}) == profiles.TASK_FILE_PROFILE == "privileged"   # released task files


@pytest.mark.parametrize("name", ["hybrid", "privileged", "vision"])
def test_configure_task_profile(name):
    task = _task(name)
    assert profiles.profile_name(task) == name
    assert profiles.uses_cameras(task) == (name != "privileged")
    assert task["graph_profile"]["runtime_privileged"] == (name != "vision")
    if name != "privileged":
        assert profiles.cameras(task) == ["cam"]


def test_run_profile(monkeypatch):
    monkeypatch.delenv("GAP_GRAPH_PROFILE", raising=False)
    assert profiles.run_profile("vision") == "vision"
    monkeypatch.setenv("GAP_GRAPH_PROFILE", "hybrid")
    assert profiles.run_profile("vision") == "hybrid"
    monkeypatch.setenv("GAP_GRAPH_PROFILE", "bogus")
    with pytest.raises(ValueError):
        profiles.run_profile("vision")


@pytest.mark.parametrize("name", ["hybrid", "privileged"])
def test_simulator_tools_are_read_only(name):
    rule = profiles.profile_tool_allowed(name)
    for writer in WRITERS:
        assert not rule(writer)
    for reader in profiles.READONLY_SIM_TOOLS:
        assert rule(reader)
    assert rule("robot.go_to_pose") and rule("perception.segment")


def test_registry_views(settings, tmp_path):
    vision = _registry(tmp_path / "open", "perceiving-objects", "verifying-grasps", "grasping-short-axis",
                       "transporting-objects")
    privileged = _registry(tmp_path / "priv", "perceiving-objects", "actuating-controls", "grasping-direct-ik",
                           "transporting-objects", "grasping-short-axis")
    settings(vision=[vision], privileged=[privileged, vision])
    v = profiles.default_skill_registries("vision")
    assert profiles.bundle_names(v[0]) == {"perceiving-objects", "verifying-grasps", "transporting-objects"}
    p = profiles.default_skill_registries("privileged")
    assert profiles.bundle_names(p[0]) == {"perceiving-objects", "actuating-controls"}     # core bundles only
    h = profiles.default_skill_registries("hybrid")
    assert len(h) == 2 and profiles.bundle_names(h[0]) == profiles.bundle_names(v[0])
    assert profiles.bundle_names(h[1]) == {"perceiving-objects-privileged", "actuating-controls"}
    assert "name: perceiving-objects-privileged" in (h[1] / "skills/perceiving-objects-privileged/SKILL.md").read_text()
    assert "name: perceiving-objects\n" in (privileged / "skills/perceiving-objects/SKILL.md").read_text()  # untouched
    assert profiles.default_skill_registries("hybrid") == h                                 # built once, reused

    # a graph written under the privileged profile runs its plain names as the -privileged bundles under hybrid
    task = {"id": "t", "environment": {"cameras": ["cam"]}}
    profiles.configure_task_profile(task, "hybrid")
    ws = tmp_path / "ws"
    (ws / "workflow").mkdir(parents=True)
    (ws / "workflow" / "workflow.json").write_text(json.dumps({"subgraphs": {
        "a": {"skill": "perceiving-objects"}, "b": {"skill": "verifying-grasps"}}}))
    (ws / "task.json").write_text(json.dumps({"graph_profile": {"name": "privileged"}}))
    aliases = profiles.skill_aliases(task, ws / "workflow")
    assert aliases == {"perceiving-objects": "perceiving-objects-privileged"}
    copy = profiles.aliased_copy(ws / "workflow", aliases, tmp_path / "copy" / "workflow")
    assert json.loads((copy / "workflow.json").read_text())["subgraphs"]["a"]["skill"] == "perceiving-objects-privileged"
    (ws / "task.json").write_text(json.dumps({"graph_profile": {"name": "vision"}}))
    assert profiles.skill_aliases(task, ws / "workflow") == {}


def test_backend_tool_rule_and_surface():
    from sim_adapters.backends.base import Backend

    B = type("B", (Backend,), {"inspect": lambda *a, **k: None, "action_spec": lambda self: {},
                                "run_episodes": lambda *a, **k: []})
    for name in ("hybrid", "privileged"):
        backend = B(_task(name))
        assert backend.tool_allowed() is profiles.readonly_tool_allowed
        surface = backend.policy_surface()
        assert surface["allowed_sim_tools"] == sorted(profiles.READONLY_SIM_TOOLS)
        assert (surface["cameras"] == ["cam"]) == (name == "hybrid")
    assert not B(_task("vision")).tool_allowed()("sim.get_object_pose")


def test_static_check_refuses_writers(tmp_path):
    graph = tmp_path / "workflow"
    (graph / "scripts").mkdir(parents=True)
    (graph / "workflow.json").write_text(json.dumps({"nodes": {"r": {"tool": "sim.reset"}}, "subgraphs": {}}))
    (graph / "scripts" / "s.py").write_text("def run(ctx):\n    ctx.tool('sim.get_object_obb', object_name='x')\n"
                                            "    ctx.tool('sim.step')\n")
    found = profiles.surface_violations(graph, profiles.readonly_tool_allowed, "hybrid")
    assert len(found) == 2 and all("sim.reset" in f or "sim.step" in f for f in found)


def test_hybrid_prompt_paragraph():
    from sim_adapters import prompt

    task = {"id": "t", "goal": "g", "environment": {"cameras": ["cam"]}, "evaluation": {}}
    profiles.configure_task_profile(task, "hybrid", [])
    text = prompt.policy_surface(task, "graph", {})
    assert profiles.HYBRID_NOTE in text and "camera observations only" not in text
    context = prompt.graph_task_context(task, {"k": 1}, "BRIEF")
    assert profiles.HYBRID_NOTE in context and "sim.*" in context


def _graph_reading_sim_state(tmp_path):
    """A graph that reads simulator state: a read-only sim.* tool node, a script calling one, a simulator import."""
    graph = tmp_path / "workflow"
    (graph / "scripts").mkdir(parents=True)
    (graph / "workflow.json").write_text(json.dumps(
        {"nodes": {"p": {"tool": "sim.get_object_pose"}, "m": {"tool": "robot.go_to_pose"}}, "subgraphs": {}}))
    (graph / "scripts" / "read_state.py").write_text(
        "import mujoco\n"
        "def run(ctx):\n    return ctx.tool('sim.get_entity_state', name='cup')\n")
    return graph


@pytest.mark.parametrize("name", ["hybrid", "privileged"])
def test_hybrid_and_privileged_programs_read_simulator_state(name, tmp_path):
    """Under hybrid and privileged a program may read the simulator state; the vision-only checks do not apply."""
    from sim_adapters.backends.base import Backend

    B = type("B", (Backend,), {"inspect": lambda *a, **k: None, "action_spec": lambda self: {},
                                "run_episodes": lambda *a, **k: []})
    backend = B(_task(name))
    graph = _graph_reading_sim_state(tmp_path)
    assert backend.tool_allowed()("sim.get_object_pose") and backend.tool_allowed()("sim.get_entity_state")
    assert profiles.surface_violations(graph, backend.tool_allowed(), backend.profile) == []
    assert profiles.authored_profile(graph) == "privileged"


def test_vision_program_may_not_read_simulator_state(tmp_path):
    from sim_adapters.backends.base import Backend

    B = type("B", (Backend,), {"inspect": lambda *a, **k: None, "action_spec": lambda self: {},
                                "run_episodes": lambda *a, **k: []})
    backend = B(_task("vision"))
    text = "\n".join(profiles.surface_violations(_graph_reading_sim_state(tmp_path), backend.tool_allowed(), "vision"))
    for needle in ("'sim.get_object_pose'", "'sim.get_entity_state'", "import of 'mujoco'"):
        assert needle in text, needle


def test_vision_static_check_refuses_simulator_access(tmp_path):
    """A vision program may not call sim.* tools, nor reach the simulator from a script without a tool call."""
    graph = tmp_path / "workflow"
    (graph / "scripts").mkdir(parents=True)
    (graph / "workflow.json").write_text(json.dumps(
        {"nodes": {"p": {"tool": "sim.get_object_pose"}, "m": {"tool": "robot.go_to_pose"}}, "subgraphs": {}}))
    (graph / "scripts" / "helpers.py").write_text("_CACHE = {}\n")
    (graph / "scripts" / "ok.py").write_text(
        "import logging\nimport numpy as np\nimport helpers as h\nlog = logging.getLogger(__name__)\n"
        "def run(ctx):\n    h._CACHE.clear()\n    return ctx.tool('robot.get_observation')\n")
    rule = profiles.vision_tool_allowed
    assert profiles.surface_violations(graph, rule, "vision") == [
        "nodes.p: privileged tool 'sim.get_object_pose' is forbidden by the vision profile"]
    (graph / "scripts" / "bad.py").write_text(
        "import mujoco\nfrom robosuite.utils import transform_utils\nimport robocasa\nimport helpers as h\n"
        "def run(ctx):\n    ctx.tool('sim.get_entity_state', name='cup')\n"
        "    reg = ctx._tool_registry\n    getattr(ctx, '_trace')\n    h.ctx._env\n    return __import__('gc')\n")
    found = profiles.surface_violations(graph, rule, "vision")
    text = "\n".join(found)
    for needle in ("'sim.get_entity_state'", "import of 'mujoco'", "import of 'robosuite.utils'",
                   "import of 'robocasa'", "private attribute '_tool_registry'", "private attribute '_trace'",
                   "private attribute '_env'", "__import__ call"):
        assert needle in text, needle
    assert all(line.startswith(("nodes.p", "scripts/bad.py")) for line in found)


def test_released_programs_pass_their_static_check():
    """Every released program passes the vision-only checks (the vision programs run unchanged)."""
    for workflow in sorted((ROOT / "privileged_code").rglob("workflow.json")):
        found = [v for v in profiles.surface_violations(workflow.parent, profiles.vision_tool_allowed, "vision")
                 if "forbidden by the vision profile (a program" in v]
        assert found == [], (workflow, found)
