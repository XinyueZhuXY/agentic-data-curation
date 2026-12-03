"""Camera calibration errors: the image is right, the numbers used to back-project it are not."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from sim_adapters.perturb.base import Cameras, Perturbation, describe_rigid, rigid
from sim_adapters.perturb.registry import register


@register("extrinsic")
class Extrinsic(Perturbation):
    """Reported camera pose off by a rigid error in the camera frame (exact size, random direction).

    `cameras` = "fixed" for exterior calibration, "wrist" for hand-eye calibration.
    For a wrist camera this composes with whatever kinematic error the robot reports.
    `rig` = true: the selected cameras are one rigid body (e.g. a stereo camera's two eyes) and share one draw,
    applied in the first selected camera's frame and carried rigidly to the others (needs `Cameras.poses`).
    """

    def __init__(self, trans_m: float, rot_deg: float, cameras: Any = "all", rig: bool = False):
        super().__init__(trans_m=trans_m, rot_deg=rot_deg, cameras=cameras, rig=bool(rig))

    def draw(self, rng: np.random.Generator, cameras: Cameras) -> dict[str, Any]:
        names = cameras.select(self.params["cameras"])
        if not self.params["rig"]:
            return {name: rigid(rng, self.params["trans_m"], self.params["rot_deg"]) for name in names}
        if not names:
            return {}
        return {"rig": rigid(rng, self.params["trans_m"], self.params["rot_deg"]), "members": names,
                "poses": cameras.poses}

    def camera_pose(self, name: str, T: np.ndarray, draw: Mapping[str, Any]) -> np.ndarray:
        if "rig" not in draw:
            return T @ draw[name] if name in draw else T
        if name not in draw["members"]:
            return T
        ref = draw["members"][0]
        if ref not in draw["poses"]:
            raise RuntimeError(f"rig extrinsic: the backend did not give {ref!r}'s pose (Cameras.poses)")
        T_ref = np.asarray(draw["poses"][ref], float)
        return T_ref @ draw["rig"] @ np.linalg.inv(T_ref) @ T     # the whole rig moved by the error in ref's frame

    def summary(self, draw: Mapping[str, Any]) -> Any:
        if "rig" in draw:
            return {"rig": "+".join(draw["members"]), **describe_rigid(draw["rig"])}
        return {name: describe_rigid(E) for name, E in draw.items()}


@register("intrinsics")
class Intrinsics(Perturbation):
    """Focal length scaled by 1 +- focal_frac, principal point shifted by pp_px in a random direction."""

    def __init__(self, focal_frac: float, pp_px: float, cameras: Any = "all"):
        super().__init__(focal_frac=focal_frac, pp_px=pp_px, cameras=cameras)

    def draw(self, rng: np.random.Generator, cameras: Cameras) -> dict[str, Any]:
        out = {}
        for name in cameras.select(self.params["cameras"]):
            scale = 1.0 + self.params["focal_frac"] * (1 if rng.random() < 0.5 else -1)
            angle = rng.uniform(0, 2 * np.pi)
            out[name] = (scale, self.params["pp_px"] * np.array([np.cos(angle), np.sin(angle)]))
        return out

    def intrinsics(self, name: str, K: np.ndarray, draw: Mapping[str, Any]) -> np.ndarray:
        if name not in draw:
            return K
        scale, shift = draw[name]
        K = np.array(K, dtype=np.float64, copy=True)
        K[0, 0] *= scale
        K[1, 1] *= scale
        K[0, 2] += shift[0]
        K[1, 2] += shift[1]
        return K

    def summary(self, draw: Mapping[str, Any]) -> Any:
        return {name: {"focal_scale": round(float(scale), 5), "pp_px": [round(float(v), 3) for v in shift]}
                for name, (scale, shift) in draw.items()}
