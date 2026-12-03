"""What a perturbation is, and the frame it acts on.

A perturbation corrupts what a vision policy is *told*, never the simulator or the
success check. It is drawn once per episode (`draw`) from its own random stream, so a
seed always carries the same errors and adding a perturbation to a preset never changes
another's draw. Per-frame noise uses its own per-step stream.

A perturbation overrides only the hooks it needs:

    camera_pose(name, T, draw)        reported 4x4 camera pose (world <- camera, OpenCV axes)
    intrinsics(name, K, draw)         reported 3x3 pinhole matrix
    depth(name, depth, true, frame, draw, rng)    metric depth image (0 = invalid)
    rgb(name, rgb, draw)              uint8 colour image
    rgb_frame(name, rgb, draw, rng)   per-frame colour noise (uses the per-frame stream)
    lag(name, draw)                   how many control steps stale this camera's images are
    hold(name, step, draw)            extra staleness at this step (a camera slower than the control rate)
    robot(draw)                       robot-side errors the backend applies to its kinematics

and declares what it needs from the backend in `needs` (e.g. "segmentation",
"joint_encoders"), so an unsupported combination is refused before an episode runs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np


@dataclass
class Cameras:
    """The cameras an episode has, and which arm each wrist camera rides on."""

    names: list[str]
    wrist: dict[str, int] = field(default_factory=dict)
    # True poses (world <- camera) of fixed cameras, filled in by the backend once the scene exists; a rig-shared
    # extrinsic error needs them to move every eye of the rig about the same point.
    poses: dict[str, np.ndarray] = field(default_factory=dict)

    def select(self, selector: Any) -> list[str]:
        """'all' | 'fixed' | 'wrist' | [names]."""
        if selector in (None, "all"):
            return list(self.names)
        if selector == "fixed":
            return [name for name in self.names if name not in self.wrist]
        if selector == "wrist":
            return [name for name in self.names if name in self.wrist]
        return [name for name in self.names if name in set(selector)]


@dataclass
class Frame:
    """One camera's view at one control step, as a backend hands it over."""

    rgb: np.ndarray | None
    depth: np.ndarray | None
    intrinsics: np.ndarray
    pose_mat: np.ndarray
    segmentation: np.ndarray | None = None     # per-pixel ids, when a perturbation needs them
    segment_ids: Mapping[str, np.ndarray] | None = None  # label -> ids (e.g. "arm" -> geom ids)


class Perturbation:
    """Base class; subclasses register with `@register("name")` in sim_adapters.perturb.registry."""

    name = "base"
    needs: tuple[str, ...] = ()

    def __init__(self, **params: Any):
        self.params = params

    def draw(self, rng: np.random.Generator, cameras: Cameras) -> dict[str, Any]:
        return {}

    def camera_pose(self, name: str, T: np.ndarray, draw: Mapping[str, Any]) -> np.ndarray:
        return T

    def intrinsics(self, name: str, K: np.ndarray, draw: Mapping[str, Any]) -> np.ndarray:
        return K

    def depth(self, name: str, depth: np.ndarray, true: np.ndarray, frame: Frame,
              draw: Mapping[str, Any], rng: np.random.Generator) -> np.ndarray:
        return depth

    def rgb(self, name: str, rgb: np.ndarray, draw: Mapping[str, Any]) -> np.ndarray:
        return rgb

    def rgb_frame(self, name: str, rgb: np.ndarray, draw: Mapping[str, Any], rng: np.random.Generator) -> np.ndarray:
        return rgb

    def lag(self, name: str, draw: Mapping[str, Any]) -> int:
        return 0

    def hold(self, name: str, step: int, draw: Mapping[str, Any]) -> int:
        return 0

    def robot(self, draw: Mapping[str, Any]) -> dict[str, Any]:
        return {}

    def summary(self, draw: Mapping[str, Any]) -> Any:
        """JSON-safe record of the draw (goes to the hidden draws file or the trial)."""
        return {}


# --- geometry helpers shared by perturbations -----------------------------------


def unit(rng: np.random.Generator) -> np.ndarray:
    v = rng.normal(size=3)
    return v / np.linalg.norm(v)


def rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


def rigid(rng: np.random.Generator, trans_m: float, rot_deg: float) -> np.ndarray:
    """4x4 error: a rotation of exactly rot_deg about a random axis, a translation of exactly trans_m."""
    E = np.eye(4)
    E[:3, :3] = rotation(unit(rng), np.radians(rot_deg))
    E[:3, 3] = trans_m * unit(rng)
    return E


def smooth_field(rng: np.random.Generator, shape: tuple[int, int], corr_px: float) -> np.ndarray:
    """Unit-variance random field with features ~corr_px across (bilinear on a random grid; numpy only)."""
    h, w = shape
    step = max(1.0, float(corr_px))
    gh, gw = int(np.ceil(h / step)) + 2, int(np.ceil(w / step)) + 2
    grid = rng.normal(size=(gh, gw)).astype(np.float32)
    y = np.arange(h) / step + rng.uniform(0, 1)
    x = np.arange(w) / step + rng.uniform(0, 1)
    y0, x0 = np.floor(y).astype(int), np.floor(x).astype(int)
    fy, fx = (y - y0)[:, None].astype(np.float32), (x - x0)[None, :].astype(np.float32)
    a, b = grid[y0][:, x0], grid[y0][:, x0 + 1]
    c, d = grid[y0 + 1][:, x0], grid[y0 + 1][:, x0 + 1]
    field = (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy
    return (field - field.mean()) / (field.std() + 1e-12)


def box_mean(image: np.ndarray, radius: int) -> np.ndarray:
    """Mean over a (2r+1)^2 window (edges clamped)."""
    r = int(radius)
    padded = np.pad(image, r, mode="edge")
    c = np.cumsum(np.cumsum(padded, 0), 1)
    c = np.pad(c, ((1, 0), (1, 0)))
    k = 2 * r + 1
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def describe_rigid(E: np.ndarray) -> dict[str, float]:
    angle = float(np.degrees(np.arccos(np.clip((np.trace(E[:3, :3]) - 1) / 2, -1, 1))))
    return {"trans_mm": round(float(np.linalg.norm(E[:3, 3])) * 1000, 3), "rot_deg": round(angle, 3)}


def pose_vec(T: np.ndarray) -> np.ndarray:
    """4x4 -> [x, y, z, qw, qx, qy, qz]."""
    R = T[:3, :3]
    w = np.sqrt(max(0.0, 1.0 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = np.copysign(np.sqrt(max(0.0, 1.0 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = np.copysign(np.sqrt(max(0.0, 1.0 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = np.copysign(np.sqrt(max(0.0, 1.0 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return np.concatenate([T[:3, 3], [w, x, y, z]])
