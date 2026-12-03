"""Decide from the scene camera whether the drawer is shut.

An open drawer shows its rim and floor in front of the cabinet face; a shut
one shows nothing there but table and the handles (which stand ~32 mm proud,
inside ``min_offset_m``). Depth points above the support (between
``min_height_m`` and ``max_height_m``) in a box in front of the measured face,
across the drawer's width, are counted: few points means closed. The arm must
be out of that box (the push retreats before this runs).
"""

from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation


class Output(TypedDict):
    route: str
    points_in_front: int
    evidence: str


def _vec(v: Any) -> np.ndarray:
    if isinstance(v, dict):
        return np.array([v["x"], v["y"], v["z"]], dtype=np.float64)
    return np.asarray(v, dtype=np.float64).reshape(3)


def run(
    ctx: NodeContext,
    observation: dict[str, Any],
    face_point: Any,
    facing: Any,
    support_z: float,
    camera_name: str = "agentview",
    half_width_m: float = 0.09,
    depth_m: float = 0.12,
    min_offset_m: float = 0.045,
    min_height_m: float = 0.012,
    max_height_m: float = 0.09,
    max_points: int = 150,
) -> Output:
    cams = observation.get("cameras") or []
    cam = next((c for c in cams if c.get("name") == camera_name), None)
    if cam is None:
        return {"route": "open", "points_in_front": -1, "evidence": f"no camera {camera_name!r}"}
    depth = np.asarray(cam["depth"], dtype=np.float64)
    k = np.asarray(cam["intrinsics"], dtype=np.float64)
    h, w = depth.shape
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    valid = np.isfinite(depth) & (depth > 0)
    pc = np.stack([(us - k[0, 2]) * depth / k[0, 0], (vs - k[1, 2]) * depth / k[1, 1], depth], axis=-1)
    r, p = cam["pose"]["rotation"], cam["pose"]["position"]
    world = pc @ Rotation.from_quat([r["x"], r["y"], r["z"], r["w"]]).as_matrix().T + np.array([p["x"], p["y"], p["z"]])
    f = _vec(facing)
    f[2] = 0.0
    f /= np.linalg.norm(f)
    lat = np.array([-f[1], f[0], 0.0])
    face = _vec(face_point)
    rel = world - face
    along, across = rel @ f, rel @ lat
    hgt = world[..., 2] - float(support_z)
    box = (valid & (along > min_offset_m) & (along < depth_m) & (np.abs(across) < half_width_m)
           & (hgt > min_height_m) & (hgt < max_height_m))
    n = int(box.sum())
    route = "closed" if n <= max_points else "open"
    far = float(np.percentile(along[box], 99)) if n > 0 else 0.0
    return {"route": route, "points_in_front": n,
            "evidence": f"{n} depth points stand in front of the cabinet face (outermost {far * 1000:.0f} mm out); "
                        f"{route}"}
