"""Timing errors: camera frames that arrive late but are paired with the current robot pose."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from sim_adapters.perturb.base import Cameras, Perturbation
from sim_adapters.perturb.registry import register


@register("frame_lag")
class FrameLag(Perturbation):
    """Each selected camera's images are `steps` control steps stale ([low, high], drawn per camera;
    `shared` = one draw for all of them, e.g. two eyes of one stereo camera on one USB stream)."""

    def __init__(self, steps: Any, cameras: Any = "all", shared: bool = False):
        super().__init__(steps=list(steps) if isinstance(steps, (list, tuple)) else [steps, steps],
                         cameras=cameras, shared=bool(shared))

    def draw(self, rng: np.random.Generator, cameras: Cameras) -> dict[str, Any]:
        low, high = self.params["steps"]
        names = cameras.select(self.params["cameras"])
        if self.params["shared"]:
            k = int(rng.integers(low, high + 1))
            return {name: k for name in names}
        return {name: int(rng.integers(low, high + 1)) for name in names}

    def lag(self, name: str, draw: Mapping[str, Any]) -> int:
        return int(draw.get(name, 0))

    def summary(self, draw: Mapping[str, Any]) -> Any:
        return dict(draw)


@register("frame_hold")
class FrameHold(Perturbation):
    """Sample-and-hold: a camera slower than the control rate delivers a new image every `period_steps` control
    steps (random phase per camera) and repeats it in between, noise included. Adds 0..period-1 steps of staleness
    on top of `frame_lag`; the reported pose stays current, as a real runner pairs the last frame with now."""

    def __init__(self, period_steps: int, cameras: Any = "all"):
        super().__init__(period_steps=int(period_steps), cameras=cameras)

    def draw(self, rng: np.random.Generator, cameras: Cameras) -> dict[str, Any]:
        n = self.params["period_steps"]
        return {name: int(rng.integers(0, n)) for name in cameras.select(self.params["cameras"])}

    def hold(self, name: str, step: int, draw: Mapping[str, Any]) -> int:
        if name not in draw:
            return 0
        return int((step - draw[name]) % self.params["period_steps"])

    def summary(self, draw: Mapping[str, Any]) -> Any:
        return {"period_steps": self.params["period_steps"], "phase": dict(draw)}
