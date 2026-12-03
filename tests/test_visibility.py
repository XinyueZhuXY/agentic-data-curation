"""The visibility report's pixel accounting and report writing on synthetic label images (no simulator needed)."""
import gzip
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "agent"))

from visibility import accounting as acc  # noqa: E402
from visibility import run as vrun  # noqa: E402
from visibility.backends import BACKENDS  # noqa: E402
from visibility.backends.base import parse_objects, task_entities  # noqa: E402


def scene(occluded: int):
    """A 20x20 view: object 0 is a 10x10 square, object 1 (the robot) a 10-wide band covering `occluded` of its rows."""
    lab = np.full((20, 20), -1, np.int16)
    lab[5:15, 5:15] = 0
    lab[5:5 + occluded, 0:20] = 1
    alone = np.array([100.0, 20.0 * occluded])
    return lab, alone


def test_counts_hidden_and_area_scaling():
    lab, alone = scene(4)
    vis, al = acc.frame_numbers(lab, alone, (20, 20))
    assert vis.tolist() == [60.0, 80.0] and al.tolist() == [100.0, 80.0]
    assert abs(1 - vis[0] / al[0] - 0.4) < 1e-9                       # 40% of the square hidden by the band
    vis2, al2 = acc.frame_numbers(lab, alone, (40, 20))               # a policy image of twice the area: counts x2
    assert vis2.tolist() == [120.0, 160.0] and al2.tolist() == [200.0, 160.0]
    out = np.full((4, 4), -1, np.int16)
    assert acc.counts(out, 2).tolist() == [0.0, 0.0]


def test_visible_never_exceeds_alone():
    lab = np.zeros((3, 3), np.int16)                                  # 9 visible pixels, alone said 8 (edge rounding)
    vis, al = acc.frame_numbers(lab, np.array([8.0]), (3, 3))
    assert vis.tolist() == [8.0]


def test_policy_labels_area_resize():
    lab = np.full((20, 20), -1, np.int16)
    lab[4:14, 4:14] = 0
    small = acc.policy_labels(lab, 2, (10, 10))
    assert small.shape == (10, 10) and (small == 0).sum() == 25       # the 10x10 square -> 5x5


def test_stats_and_flags():
    vis = np.array([30.0, 40.0, 20.0])
    alone = np.array([100.0, 100.0, 100.0])
    s = acc.stats(vis, alone)
    assert s["px_med"] == 30.0 and abs(s["hidden_med"] - 0.7) < 1e-9 and s["in_view"] == 1.0
    out_of_view = acc.stats(np.zeros(3), np.zeros(3))
    assert out_of_view["hidden_med"] is None and out_of_view["in_view"] == 0.0
    absent = acc.stats(np.array([30.0, np.nan]), np.array([100.0, np.nan]))   # a scene without the object: left out
    assert absent["n"] == 1 and absent["px_med"] == 30.0 and absent["in_view"] == 1.0
    summary = {"grasp": {"objects": {"cube": {"cam": s}, "robot": {"cam": s}}}}
    fl = acc.flags(summary, ["cube", "robot"], ["cam"], [False, True])
    assert len(fl) == 1 and "cube" in fl[0] and "< 50 px" in fl[0] and "more than half hidden" in fl[0]


def test_summarize_steps_and_outcome_parts():
    def ep(key, node, success, present=(True, True)):
        T = 4
        v = np.ones((T, 1, 2), np.float32) * 10
        return {"key": key, "rows": list(range(T)), "T": T, "node": node, "success": success, "vis": v,
                "alone": v * 2, "present": list(present)}
    names = ["cube", "robot"]
    by_step, labelled = acc.summarize([ep("a", ["reach", "reach", "grasp", "grasp"], None)], ["cam"], names)
    assert labelled and list(by_step) == ["reach", "grasp"]
    assert abs(by_step["grasp"]["objects"]["cube"]["cam"]["hidden_med"] - 0.5) < 1e-9
    parts, labelled = acc.summarize([ep("f", None, False), ep("s", None, True, (False, True))], ["cam"], names, buckets=2)
    assert not labelled and list(parts) == ["success|00–50%", "success|50–100%", "failure|00–50%", "failure|50–100%"]
    assert "cube" not in parts["success|00–50%"]["objects"] and "cube" in parts["failure|00–50%"]["objects"]


def test_overlay_png(tmp_path):
    lab, _ = scene(4)
    img = np.full((20, 20, 3), 200, np.uint8)
    acc.overlay_png(tmp_path / "o.png", {"cam": img}, {"cam": lab}, ["cam"], ["cube", "robot"], "t")
    assert (tmp_path / "o.png").stat().st_size > 0


def test_cli_inputs():
    assert vrun.parse_cams("agentview:84,robot0_eye_in_hand:84") == {"agentview": (84, 84), "robot0_eye_in_hand": (84, 84)}
    assert vrun.parse_cams("top:640x480") == {"top": (480, 640)}
    assert parse_objects("plate=a+b,holder=c") == {"plate": ["a", "b"], "holder": ["c"]}
    eps = [{"key": str(i), "success": i % 3 == 0} for i in range(30)]
    sel = vrun.select(eps, "eval", 10)
    assert len(sel) == 10 and sum(not e["success"] for e in sel) == 5


def test_every_setting_has_a_backend():
    """Every agent run configures a visibility backend that exists, with cameras, and its task's entities resolve."""
    runs = sorted((ROOT / "agent" / "controller" / "runs").glob("*.json"))
    assert runs
    for f in runs:
        vc = json.loads(f.read_text())["task_meta"].get("visibility")
        assert vc, f"{f.name}: no task_meta.visibility"
        assert vc["backend"] in BACKENDS and vc["setting"] == f.stem
        assert vrun.parse_cams(vc["cameras"])
        tj = ROOT / "agent" / "failure_analysis" / "tasks" / f.stem / "task.json"
        assert not tj.exists() or task_entities(tj), f"{f.stem}: no measured entities"


def test_end_to_end_with_a_fake_backend(tmp_path, monkeypatch):
    """run.py with a stand-in backend: demos with step labels -> VISIBILITY.md, summary.json, frames.csv.gz."""
    import h5py
    data = tmp_path / "demo.hdf5"
    with h5py.File(data, "w") as h:
        for k in range(2):
            g = h.create_group(f"data/demo_{k}")
            g.create_dataset("states", data=np.zeros((10, 3)))
            g.create_dataset("step_index", data=np.array([0] * 5 + [1] * 5))
            g.attrs["seed"] = 100 + k
            g.attrs["step_names"] = json.dumps(["reach", "grasp"])

    class Fake:
        def __init__(self, cfg):
            self.cfg = cfg

        def open(self, ep):
            return 10

        def objects(self):
            return ["cube", "robot"], [["cube_body"], ["base and its child bodies"]], [False, True]

        def render(self, t, rgb=False):
            lab, alone = scene(4 if t >= 5 else 0)
            return {"cam": {"labels": lab, "alone": alone, "rgb": np.zeros((20, 20, 3), np.uint8) if rgb else None}}

        def close(self):
            pass

    import visibility.backends as vb
    monkeypatch.setattr(vb, "get", lambda name: Fake)
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["run.py", "--setting", "x", "--backend", "fake", "--cams", "cam:20",
                                      "--data", str(data), "--out", str(out), "--workers", "1", "--stride", "1"])
    vrun.main()
    md = (out / "VISIBILITY.md").read_text()
    assert "### reach" in md and "### grasp" in md and "| cube | 100 (100–100) · 0% · 100% |" in md
    s = json.loads((out / "summary.json").read_text())
    assert abs(s["segments"]["grasp"]["objects"]["cube"]["cam"]["hidden_med"] - 0.4) < 1e-9
    with gzip.open(out / "frames.csv.gz", "rt") as fh:
        assert len(fh.read().strip().splitlines()) == 1 + 2 * 10 * 2
    assert len(list((out / "overlays").glob("*.png"))) == 3
