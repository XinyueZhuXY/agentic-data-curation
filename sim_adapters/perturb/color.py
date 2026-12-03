"""Colour errors: per-camera white balance and exposure."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from sim_adapters.perturb.base import Cameras, Perturbation
from sim_adapters.perturb.registry import register


@register("colour")
class Colour(Perturbation):
    """RGB gains U(gain), brightness offset U(+-brightness); `tint` multiplies the selected cameras' RGB."""

    def __init__(self, gain: Any = (1.0, 1.0), brightness: float = 0.0, tint: Any = None,
                 tint_cameras: Any = "wrist", cameras: Any = "all"):
        super().__init__(gain=list(gain), brightness=brightness, tint=list(tint) if tint else None,
                         tint_cameras=tint_cameras, cameras=cameras)

    def draw(self, rng: np.random.Generator, cameras: Cameras) -> dict[str, Any]:
        tinted = set(cameras.select(self.params["tint_cameras"])) if self.params["tint"] else set()
        out = {}
        for name in cameras.select(self.params["cameras"]):
            gain = rng.uniform(*self.params["gain"], 3)
            if name in tinted:
                gain = gain * np.asarray(self.params["tint"], float)
            out[name] = (gain, float(rng.uniform(-self.params["brightness"], self.params["brightness"])))
        return out

    def rgb(self, name: str, rgb: np.ndarray, draw: Mapping[str, Any]) -> np.ndarray:
        if name not in draw:
            return rgb
        gain, brightness = draw[name]
        return np.clip(rgb.astype(np.float32) * gain + brightness, 0, 255).astype(np.uint8)

    def summary(self, draw: Mapping[str, Any]) -> Any:
        return {name: {"gain": [round(float(v), 4) for v in gain], "brightness": round(b, 3)}
                for name, (gain, b) in draw.items()}


@register("rgb_noise")
class RgbNoise(Perturbation):
    """Per-frame sensor noise: Gaussian, `sigma_dn` grey levels per channel, new every captured frame."""

    def __init__(self, sigma_dn: float, cameras: Any = "all"):
        super().__init__(sigma_dn=float(sigma_dn), cameras=cameras)

    def draw(self, rng: np.random.Generator, cameras: Cameras) -> dict[str, Any]:
        return {name: True for name in cameras.select(self.params["cameras"])}

    def rgb_frame(self, name: str, rgb: np.ndarray, draw: Mapping[str, Any], rng: np.random.Generator) -> np.ndarray:
        if name not in draw:
            return rgb
        noisy = rng.standard_normal(rgb.shape, dtype=np.float32)
        noisy *= self.params["sigma_dn"]
        noisy += rgb
        np.clip(noisy, 0, 255, out=noisy)
        return np.rint(noisy, out=noisy).astype(np.uint8)

    def summary(self, draw: Mapping[str, Any]) -> Any:
        return {"sigma_dn": self.params["sigma_dn"], "cameras": sorted(draw)}
