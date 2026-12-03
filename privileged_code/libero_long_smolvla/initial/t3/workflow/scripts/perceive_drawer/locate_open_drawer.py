"""Measure the open drawer below a cabinet face found by locating-fixture-faces.

The face skill returns the cabinet's front (the closed drawers above the open
one): its centre, outward normal and bottom edge. Below that edge the open
drawer stands out of the face along the normal. From the same camera's depth:

- the drawer's front panel: the outermost points along the normal of the rim
  band (``rim_band_m`` above the support: the panel's and side walls' top edges,
  above the handle and the floor) within the face's width;
- the drawer floor: the median height of points between the walls just above
  the support (``floor_band_m``);
- the drawer's centre line: the face centre's lateral position (the drawers
  share the cabinet's centre line).

Returns ``front_point`` (centre line, on the front panel's outer face),
``face_point`` (centre line, on the face plane), ``facing`` (the outward normal,
levelled) and ``floor_z``, all in the camera's world frame, and the opening.
"""

from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation


class Output(TypedDict):
    route: str
    front_point: dict[str, float]
    face_point: dict[str, float]
    facing: dict[str, float]
    opening_m: float
    floor_z: float
    evidence: str


def _vec(v: Any) -> np.ndarray:
    if isinstance(v, dict):
        return np.array([v["x"], v["y"], v["z"]], dtype=np.float64)
    return np.asarray(v, dtype=np.float64).reshape(3)


def _v3(a: np.ndarray) -> dict[str, float]:
    return {"x": float(a[0]), "y": float(a[1]), "z": float(a[2])}


def _world(cam: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    depth = np.asarray(cam["depth"], dtype=np.float64)
    k = np.asarray(cam["intrinsics"], dtype=np.float64)
    h, w = depth.shape
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    valid = np.isfinite(depth) & (depth > 0)
    z = np.where(valid, depth, 0.0)
    pc = np.stack([(us - k[0, 2]) * z / k[0, 0], (vs - k[1, 2]) * z / k[1, 1], z], axis=-1)
    r, p = cam["pose"]["rotation"], cam["pose"]["position"]
    m = Rotation.from_quat([r["x"], r["y"], r["z"], r["w"]]).as_matrix()
    return pc @ m.T + np.array([p["x"], p["y"], p["z"]]), valid


def run(
    ctx: NodeContext,
    observation: dict[str, Any],
    face_route: str,
    face_center: Any,
    face_normal: Any,
    face_width_m: float,
    plane_point: Any,
    plane_normal: Any,
    camera_name: str = "agentview",
    rim_band_m: Any = (0.062, 0.100),
    floor_band_m: Any = (0.012, 0.045),
    min_opening_m: float = 0.03,
    max_opening_m: float = 0.25,
    min_points: int = 20,
) -> Output:
    if face_route != "found":
        return _none(f"no cabinet face to measure the drawer from (face skill: {face_route})")
    cams = observation.get("cameras") or []
    cam = next((c for c in cams if c.get("name") == camera_name), None)
    if cam is None:
        return _none(f"no camera {camera_name!r}")
    world, valid = _world(cam)
    p0, n = _vec(plane_point), _vec(plane_normal)
    n /= np.linalg.norm(n)
    height = np.where(valid, (world - p0) @ n, np.nan)
    f = _vec(face_normal)
    f[2] = 0.0
    f /= np.linalg.norm(f)
    lat = np.array([-f[1], f[0], 0.0])
    c = _vec(face_center)
    rel = world - c
    along, across = rel @ f, rel @ lat
    half = 0.5 * float(face_width_m)
    rim = (valid & (height >= rim_band_m[0]) & (height <= rim_band_m[1]) & (along > 0.01)
           & (along < max_opening_m) & (np.abs(across) < 0.6 * half))
    if rim.sum() < min_points:
        return _none(f"only {int(rim.sum())} rim points in front of the face: no open drawer")
    front = float(np.percentile(along[rim], 99))
    if front < min_opening_m:
        return _none(f"drawer front only {front * 1000:.0f} mm out of the face")
    floor = (valid & (height >= floor_band_m[0]) & (height <= floor_band_m[1]) & (along > 0.01)
             & (along < front - 0.02) & (np.abs(across) < 0.7 * half))
    floor_z = float(np.median(world[floor][:, 2])) if floor.sum() > 50 else float(p0[2] + 0.024)
    base = c.copy()
    base[2] = floor_z
    front_pt = base + front * f
    return {"route": "found", "front_point": _v3(front_pt), "face_point": _v3(base), "facing": _v3(f),
            "opening_m": front, "floor_z": floor_z,
            "evidence": (f"drawer front {front * 1000:.0f} mm out of the face from {int(rim.sum())} rim px; floor at "
                         f"z={floor_z:.3f} from {int(floor.sum())} px")}


def _none(why: str) -> Output:
    zero = {"x": 0.0, "y": 0.0, "z": 0.0}
    return {"route": "not_found", "front_point": zero, "face_point": zero, "facing": zero, "opening_m": 0.0,
            "floor_z": 0.0, "evidence": why}
