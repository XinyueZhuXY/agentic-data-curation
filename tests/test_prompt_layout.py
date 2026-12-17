"""The graph prompt: the clean five-part layout for every profile, and the legacy prompt."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sim_adapters import profiles, prompt, workspace  # noqa: E402
from sim_adapters.backends.base import Backend  # noqa: E402

SECTIONS = ["## 1. The task", "## 2. The robot and what it senses", "## 3. Rules", "## 4. How to build the graph",
            "## 5. How to test and finish"]
MEASURED = {
    "success": {"source": "Env._check_success", "predicate": "a AND b", "terms": {"a": "lid shut", "b": "pod in"}},
    "control": {"controller": "OSC", "control_freq_hz": 20.0},
    "graph_runtime": {"pose_contract": ["poses are in the robot-base frame"],
                      "tools": {"robot.get_ee_pose": "available; TCP pose", "robot.solve_ik": "not configured"},
                      "checkpoints": ["Sidecars are checkpoints/<subgraph>.py"]},
    "determinism": {"deterministic": True, "num_seeds": 3, "max_difference": 0.0},
}


class FakeBackend(Backend):
    """A backend without a simulator: a fixed schema and briefing."""

    def inspect(self, *, briefing_seeds, determinism_seeds):
        return {"objects": {"pod": "[x,y,z,qw,qx,qy,qz]"}}, json.loads(json.dumps(MEASURED))

    def vision_state_schema(self):
        return {"cameras": {"cam": {"images.rgb": "uint8"}}, "robot": {"q": "joints"}}

    def action_spec(self):
        return {}

    def run_episodes(self, *args, **kwargs):
        return []

    def runtime_notes(self, mode):
        return "Runtime note."


def task(profile: str) -> dict:
    t = {"id": "t", "goal": "Do it.", "language_description": "Put the pod in.",
         "environment": {"cameras": ["cam"]},
         "evaluation": {"acceptance_success_rate": 0.98, "comparator": ">=", "development_episode_budget": 100,
                        "splits": {"development": {"horizon": 400, "num_trials": 200, "seed_start": 7000000},
                                   "final": {"horizon": 400, "num_trials": 500, "seed_start": 7100000}}}}
    profiles.configure_task_profile(t, profile, [])
    return t


@pytest.mark.parametrize("profile", ["vision", "hybrid", "privileged"])
@pytest.mark.parametrize("measured", [None, MEASURED])
def test_graph_prompt_has_the_five_parts(profile, measured, tmp_path: Path):
    t = task(profile)
    text = prompt.build_prompt(t, "graph", run_dir=tmp_path, schema={"k": 1}, briefing_text=None,
                               skill_inline="Skills: `a`.", backend=FakeBackend(t), measured=measured,
                               reference_files=["task.json", "tools.md"])
    positions = [text.index(s) for s in SECTIONS]
    text = " ".join(text.split())                                    # prose is re-wrapped
    assert positions == sorted(positions)
    assert "{{" not in text and "```json" not in text            # no inline task JSON or schema
    assert "7000000-7000199" in text and "7100000-7100499" in text and ">= 98%" in text
    assert "`tools.md`" in text and "Runtime note." in text
    if measured:
        assert "lid shut" in text and "Sidecars are checkpoints" in text and "`robot.solve_ik`" in text
    vision_only = ("must originate from camera observations", "sees only cameras and proprioception")
    if profile == "vision":
        assert all(phrase in text for phrase in vision_only)
    else:
        assert not any(phrase in text for phrase in vision_only)
        assert "reads the simulator state" in text
    if profile == "hybrid":
        assert profiles.HYBRID_NOTE in text


def test_legacy_prompt_is_the_released_template(tmp_path: Path):
    t = task("hybrid")
    text = prompt.build_prompt(t, "graph", run_dir=tmp_path, schema={"k": 1}, briefing_text="BRIEF",
                               skill_inline="Skills: `a`.", backend=FakeBackend(t), style="legacy")
    assert text.startswith("# Graph as Policy") and "## 1. The task" not in text
    assert '"seed_start": 7000000' in text and "BRIEF" in text and profiles.HYBRID_NOTE in text
    with pytest.raises(ValueError):
        prompt.build_prompt(t, "graph", run_dir=tmp_path, schema={}, briefing_text=None, skill_inline="",
                            backend=FakeBackend(t), style="other")


def test_tools_reference_holds_the_contract():
    text = prompt.tools_reference(MEASURED, {"profile": "hybrid", "forbidden_runtime_rule": "no writes",
                                             "allowed_sim_tools": ["sim.get_object_pose"]})
    assert "| `robot.solve_ik` | not configured |" in text and "poses are in the robot-base frame" in text
    assert "no writes" in text and "`sim.get_object_pose`" in text


@pytest.mark.parametrize("style", ["clean", "legacy"])
@pytest.mark.parametrize("profile", ["hybrid", "privileged", "vision"])
def test_workspace(style, profile, tmp_path: Path, monkeypatch):
    """A graph workspace: the prompt names the reference files that exist; the helper scripts guard the held-out run."""
    monkeypatch.setattr(workspace, "load_backend", FakeBackend)
    monkeypatch.setattr(workspace.site, "runs_root", lambda: tmp_path / "runs")
    task_file = tmp_path / "task.json"
    task_file.write_text("{}")
    monkeypatch.setattr(workspace, "load_task_spec", lambda path: {k: v for k, v in task("privileged").items()
                                                                   if k != "graph_profile"})
    ws = workspace.build_workspace(task_file, tmp_path / "ws", mode="graph", profile=profile, isolate=False,
                                   prompt_style=style)
    text = (ws / "prompt.md").read_text()
    manifest = json.loads((ws / "manifest.json").read_text())
    assert manifest["prompt_style"] == style and manifest["graph_profile"]["name"] == profile
    if style == "clean":
        assert (ws / "tools.md").exists() and "## 5. How to test and finish" in text
        for name in ("task.json", "briefing.md", "tools.md", "skill_catalog.md", "README.md"):
            assert f"`{name}`" in text, name
        assert ("`debug_state_schema.json`" in text) == (profile == "vision")
    else:
        assert not (ws / "tools.md").exists() and "## Graph artifact contract" in text
    final = (ws / "rollout_final.sh").read_text()
    assert 'final.json" ] ||' in final and "held-out split runs once per workspace" in final
    assert 'workflow/workflow.json" ] ||' in (ws / "show_graph.sh").read_text()
