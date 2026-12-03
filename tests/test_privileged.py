"""The shared privileged tools (sim_adapters/privileged.py) against the spec, on a small mock scene, and the SimScale
provider on a mocked episode (Isaac Sim is not needed)."""

import json
import math
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sim_adapters import privileged_spec as spec  # noqa: E402
from sim_adapters.privileged import PrivilegedTools, SceneProvider, fold_yaw, register  # noqa: E402


def _q_yaw(deg):
    h = math.radians(deg) / 2
    return np.array([math.cos(h), 0.0, 0.0, math.sin(h)])


class Scene(SceneProvider):
    """A tray (fixture) with a 0.2 x 0.1 x 0.02 m box lying on it, a drawer with one slide, a native success flag."""

    frame_convention = "test_world"

    def __init__(self):
        self.poses = {"box": (np.array([0.1, 0.0, 0.03]), _q_yaw(30)),
                      "tray": (np.array([0.0, 0.0, 0.01]), _q_yaw(0)),
                      "drawer": (np.array([0.5, 0.0, 0.2]), _q_yaw(0))}
        self.half = {"box": np.array([0.1, 0.05, 0.01]), "tray": np.array([0.3, 0.3, 0.01]),
                     "drawer": np.array([0.2, 0.2, 0.1])}
        self.slide = 0.05
        self.ok = False
        self.held = False

    def names(self):
        return list(self.poses)

    def movable(self, name):
        return name == "box"

    def pose(self, name):
        return self.poses[name]

    def box(self, name):
        p, q = self.poses[name]
        return p, self.half[name], q

    def parts(self, name):
        return ["drawer_body", "drawer_handle"] if name == "drawer" else []

    def part_box(self, name, part):
        return np.array([0.7, 0.0, 0.2]), np.array([0.01, 0.05, 0.01]), _q_yaw(0)

    def articulations(self, name):
        return ["slide"] if name == "drawer" else []

    def articulation(self, name, articulation):
        return {"kind": "prismatic", "axis": [1, 0, 0], "pivot": [0.5, 0, 0.2], "position": self.slide,
                "velocity": 0.0, "lower": 0.0, "upper": 0.2, "parent": "drawer", "child": "drawer_body"}

    def velocity(self, name):
        return np.zeros(3), np.zeros(3)

    def touching(self, a, b):
        return {a, b} == {"box", "tray"} or (a == "box" and b is None)

    def arms(self):
        return ["left", "right"]

    def holding(self, name, arm=""):
        return {"left": self.held and name == "box", "right": False}

    def success(self):
        return self.ok

    def step(self):
        return 7


@pytest.fixture()
def tools():
    t = PrivilegedTools(Scene())
    t.remember_start()
    return t


def test_every_spec_tool_has_the_spec_fields(tools):
    calls = {
        "sim.list_objects": {}, "sim.get_object_pose": {"object_name": "box"},
        "sim.get_object_obb": {"object_name": "box"},
        "sim.get_part_obb": {"object_name": "drawer", "part_name": "handle"},
        "sim.list_features": {"entity": "drawer"}, "sim.get_feature": {"entity": "drawer", "feature": "handle"},
        "sim.get_entity_state": {"entity": "box"}, "sim.list_articulations": {},
        "sim.get_articulation": {"entity": "drawer"}, "sim.evaluate_condition": {"condition": {"success": {}}},
        "sim.get_success": {},
    }
    assert set(calls) == spec.SPEC_TOOLS
    for name, args in calls.items():
        result = tools.functions()[name](**args)
        assert not spec.check_result(name, result), (name, spec.check_result(name, result))
        json.dumps(result)


def test_obb_grasp_yaw_and_kinds(tools):
    obb = tools.get_object_obb("box")
    assert obb["obb"]["extent"] == {"x": 0.1, "y": 0.05, "z": 0.01}           # half extents
    assert obb["grasp_yaw"] == pytest.approx(30.0)
    assert fold_yaw(210.0) == pytest.approx(30.0) and fold_yaw(-90.0) == pytest.approx(90.0)
    kinds = {o["name"]: o["kind"] for o in tools.list_objects()["objects"]}
    assert kinds == {"box": "object", "tray": "fixture", "drawer": "articulation"}


def test_names_resolve_like_gap(tools):
    assert tools.get_object_pose("the Box")["name"] == "box"
    assert tools.get_part_obb("drawer", "handle")["name"] == "drawer_handle"
    with pytest.raises(Exception):
        tools.get_object_pose("cup")


def test_articulation_progress(tools):
    art = tools.get_articulation("drawer")["articulation"]
    assert art["progress"] == pytest.approx(0.25) and art["units"] == "m" and art["kind"] == "prismatic"
    cond = {"articulation": {"entity": "drawer", "progress": 0.2}}
    assert tools.evaluate_condition(cond)["satisfied"]
    assert not tools.evaluate_condition({"articulation": {"entity": "drawer", "progress": 0.5}})["satisfied"]


def test_conditions(tools):
    ev = lambda c: tools.evaluate_condition(c)["satisfied"]  # noqa: E731
    assert ev({"on": {"entity": "box", "support": "tray"}})
    assert ev({"on": {"entity": "box", "support": "tray", "strict": True}})              # with contact
    assert ev({"inside": {"entity": "box", "container": "tray", "tolerance_m": 0.0}}) is False  # above the tray top
    assert ev({"touching": {"a": "box", "b": "tray"}}) and not ev({"touching": {"a": "tray", "b": "drawer"}})
    assert ev({"near": {"entity": "box", "position": [0.1, 0.0, 0.03]}})
    assert ev({"near": {"entity": "box", "reference": "tray", "distance_m": 0.2, "axes": "xy"}})
    assert ev({"settled": {"entity": "box"}}) and ev({"upright": {"entity": "box"}})
    assert not ev({"holding": {"entity": "box"}})
    tools.p.held = True
    assert ev({"holding": {"entity": "box", "arm": "left"}}) and not ev({"holding": {"entity": "box", "arm": "right"}})
    assert ev({"all": [{"settled": {"entity": "box"}}, {"not": {"success": {}}}]})
    assert ev([{"settled": {"entity": "box"}}])                                             # a list is `all`
    tools.p.ok = True
    assert ev({"success": {}}) and ev({"task_success": {}}) and tools.get_success() == {
        "success": True, "frames": 7, "source": "privileged"}
    with pytest.raises(Exception):
        ev({"teleport": {}})
    with pytest.raises(Exception):
        ev({"on": {"entity": "box", "support": "tray", "speed": 1}})


def test_unavailable_answers_are_refused_not_guessed():
    class Bare(Scene):
        def touching(self, a, b):
            return None

        def velocity(self, name):
            return None

    t = PrivilegedTools(Bare())
    for cond in ({"touching": {"a": "box", "b": "tray"}}, {"settled": {"entity": "box"}},
                 {"on": {"entity": "box", "support": "tray", "strict": True}}):
        with pytest.raises(Exception):
            t.evaluate_condition(cond)


def test_register_replaces_a_connector_tool_with_the_spec_one(tools):
    from gap_core.tools import ToolRegistry

    registry = ToolRegistry()
    registry.register_callable("sim.get_object_pose", lambda object_name: {"old": True}, summary="old")
    names = register(registry, tools)
    assert set(names) == spec.SPEC_TOOLS
    assert registry.invoke("sim.get_object_pose", None, object_name="box")["name"] == "box"


def test_readonly_allowlist_holds_the_spec():
    from sim_adapters import profiles

    assert spec.SPEC_TOOLS <= profiles.READONLY_SIM_TOOLS
    for writer in ("sim.reset", "sim.step", "sim.save_video", "sim.enable_video", "sim.attach", "sim.next_goal"):
        assert not profiles.readonly_tool_allowed(writer)
    assert profiles.readonly_tool_allowed("robot.go_to_pose")
    assert not profiles.vision_tool_allowed("sim.get_object_pose")


# --------------------------------------------------------------------------- SimScale, mocked
class _Tensor:
    def __init__(self, value):
        self.value = np.asarray(value, dtype=np.float64)

    def __getitem__(self, index):
        return _Tensor(self.value[index])

    def cpu(self):
        return self

    def numpy(self):
        return self.value


def test_yamlab_provider_on_a_mocked_episode(tmp_path, monkeypatch):
    data_root = tmp_path / "data"
    for name, asset, size in (("pot", "Pot/pot_033", (0.3, 0.2, 0.12)), ("cooktop", "Cooktop/cooktop_033",
                                                                         (0.4, 0.4, 0.05))):
        folder = data_root / "objects" / asset
        folder.mkdir(parents=True)
        (folder / "asset_size.json").write_text(json.dumps({"size": dict(zip("xyz", size))}))
    yam_env = types.ModuleType("yam_env")
    yam_env.DATA_ROOT = data_root
    yam_env.ASSET = {"pot": "Pot/pot_033", "cooktop": "Cooktop/cooktop_033"}
    monkeypatch.setitem(sys.modules, "yam_env", yam_env)
    from sim_adapters.backends.yamlab import privileged as yp

    def obj(pos):
        return types.SimpleNamespace(data=types.SimpleNamespace(root_lin_vel_w=_Tensor([[0, 0, 0]]),
                                                                root_ang_vel_w=_Tensor([[0, 0, 0]])))

    env = types.SimpleNamespace(scene={"pot": obj(0), "cooktop": obj(0)},
                                robot=types.SimpleNamespace(is_grasping=lambda: ([True], [False])))
    poses = {"pot": (np.array([0.5, 0.1, 0.82]), _q_yaw(0)), "cooktop": (np.array([0.5, -0.2, 0.78]), _q_yaw(90))}
    episode = types.SimpleNamespace(env=env, object_pose=lambda n: poses[n], success=lambda: False, frames=12,
                                    done=False, stage_flags=lambda: {"pick_latched": False})
    registered = {}
    connector = types.SimpleNamespace(episode=episode)
    yp.register(connector, lambda name, fn, summary: registered.__setitem__(name, fn))
    assert set(registered) == spec.SPEC_TOOLS
    obb = registered["sim.get_object_obb"](object_name="pot")
    assert obb["obb"]["extent"]["x"] == pytest.approx(0.15) and not spec.check_result("sim.get_object_obb", obb)
    assert registered["sim.get_success"]() == {"success": False, "frames": 12, "source": "privileged"}
    ev = lambda c: registered["sim.evaluate_condition"](condition=c)  # noqa: E731
    assert ev({"holding": {"entity": "pot", "arm": "left"}})["satisfied"]
    assert not ev({"holding": {"entity": "cooktop"}})["satisfied"]
    assert ev({"settled": {"entity": "pot"}})["satisfied"] and ev({"upright": {"entity": "pot"}})["satisfied"]
    assert ev({"near": {"entity": "pot", "reference": "cooktop", "distance_m": 0.31, "axes": "xy"}})["satisfied"]
    assert ev({"success": {}})["diagnostics"]["detail"] == {"pick_latched": False}
    with pytest.raises(Exception):                  # no contact sensors: refused, not guessed
        ev({"touching": {"a": "pot", "b": "cooktop"}})
