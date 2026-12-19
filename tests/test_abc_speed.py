"""ABC throughput improvements must preserve camera inputs and evaluation decisions."""
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.abc_sim import eval as abc_eval
from benchmarks.abc_sim import prepare_abc as prep


def test_sweep_step_reads_native_result_once():
    result = {"success": False, "ever_success": True, "reward": 0.5}
    seen = []

    def step(action, *, render_obs):
        seen.append((action.dtype, render_obs))
        return None, 0.5, False, False, {"task_eval": result}

    sim = SimpleNamespace(env=SimpleNamespace(step=step))
    assert abc_eval._sweep_step(sim, np.ones(14)) is result
    assert seen == [(np.float32, False)]


def test_render_balancing_preserves_episode_assignments():
    lengths = [900, 100, 800, 100, 700, 100]
    items = [(i, f"demo_{i}", str(i % 2)) for i in range(len(lengths))]
    groups = prep._balance_jobs(items, lengths, 2)
    assert sorted(item for group in groups for item in group) == items
    assert max(sum(lengths[i] for i, *_ in group) for group in groups) <= 1600


def test_packed_camera_pixels_match_original_letterbox():
    rng = np.random.default_rng(101)
    for shape in [(168, 224), (224, 224)]:
        views = [rng.integers(0, 256, (*shape, 3), dtype=np.uint8) for _ in prep.CAMERAS]
        expected = np.concatenate([prep.letterbox_pad_rgb(img) for img in views])
        np.testing.assert_array_equal(prep._stack_frame(views), expected)


def test_eval_episode_iterator_supports_static_and_queue():
    from queue import Queue

    static = [(10, True), (11, False)]
    assert list(abc_eval._iter_episodes({"episodes": static})) == static
    q = Queue()
    for item in static:
        q.put(item)
    q.put(None)
    assert list(abc_eval._iter_episodes({"episodes": [], "queue": q})) == static


def test_swa_average_checkpoints_and_norm_guard(tmp_path):
    torch = pytest.importorskip("torch")
    from policies.abc.train import average_checkpoints

    ns = {"state": {"mean": np.array([1.0, 2.0]), "std": np.array([0.5, 0.5])}}
    p1, p2, out = tmp_path / "1.pt", tmp_path / "2.pt", tmp_path / "swa.pt"
    torch.save({"model": {"w": torch.tensor([1.0, 3.0]), "step": torch.tensor(5)}, "norm_stats": ns}, p1)
    torch.save({"model": {"w": torch.tensor([3.0, 7.0]), "step": torch.tensor(6)}, "norm_stats": ns}, p2)
    average_checkpoints([p1, p2], out)
    got = torch.load(out, map_location="cpu", weights_only=False)
    torch.testing.assert_close(got["model"]["w"], torch.tensor([2.0, 5.0]))
    assert int(got["model"]["step"]) == 5 and len(got["swa_sources"]) == 2

    p_bad = tmp_path / "bad.pt"
    bad_ns = {"state": {"mean": np.array([9.0, 2.0]), "std": np.array([0.5, 0.5])}}
    torch.save({"model": {"w": torch.tensor([3.0, 7.0]), "step": torch.tensor(6)}, "norm_stats": bad_ns}, p_bad)
    with pytest.raises(ValueError, match="norm_stats"):
        average_checkpoints([p1, p_bad], tmp_path / "fail.pt")
