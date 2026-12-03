"""How far the fingertips reach below the hand pose the arm reports, read from depth.

The connector's public hand pose is not at the fingertips. With the hand
pointing down in the fixed camera's view, the lowest depth points of the hand
inside a small column under the reported pose are the fingertip ends; their
drop below the reported pose is what a grasp height must add. The hand body is
widest along the direction its jaws close, so the principal axis of its lower
part in plan view is the closing axis in the world. Measured once, before the
arm moves, from the same observation the peg is found in.
"""

import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)


class Output(TypedDict):
    tip_drop_m: float
    close_axis: dict[str, float]
    n_points: int
    evidence: str


def run(
    ctx: NodeContext,
    observation: dict[str, Any],
    camera_name: str = "base_camera",
    column_half_m: Any = (0.05, 0.07),
    min_z_m: float = 0.08,
    low_percentile: float = 0.5,
    drop_range_m: Any = (0.05, 0.16),
    default_drop_m: float = 0.113,
    body_band_m: Any = (0.035, 0.09),
) -> Output:
    cam = next(c for c in (observation.get("cameras") or []) if c.get("name") == camera_name)
    arm = (observation.get("arms") or [{}])[0]
    ee = arm["ee_pose"]["position"]
    depth = np.asarray(cam["depth"], dtype=float)
    k = np.asarray(cam["intrinsics"], dtype=float)
    h, w = depth.shape
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    valid = np.isfinite(depth) & (depth > 0)
    pc = np.stack([(us - k[0, 2]) * depth / k[0, 0], (vs - k[1, 2]) * depth / k[1, 1], depth], -1)
    r, t = cam["pose"]["rotation"], cam["pose"]["position"]
    R = Rotation.from_quat([r["x"], r["y"], r["z"], r["w"]]).as_matrix()
    world = pc @ R.T + np.array([t["x"], t["y"], t["z"]])
    sel = (valid & (np.abs(world[..., 0] - ee["x"]) < column_half_m[0])
           & (np.abs(world[..., 1] - ee["y"]) < column_half_m[1]) & (world[..., 2] > min_z_m)
           & (world[..., 2] < ee["z"]))
    n = int(sel.sum())
    if n < 50:
        drop = default_drop_m
        ev = f"only {n} hand points under the reported pose; using {default_drop_m:.3f} m"
    else:
        low = float(np.percentile(world[sel][:, 2], low_percentile))
        drop = float(ee["z"] - low)
        ev = f"{n} hand points; fingertips {drop * 1000:.0f} mm below the reported hand pose"
        if not (drop_range_m[0] <= drop <= drop_range_m[1]):
            ev += f" (outside {drop_range_m}; using {default_drop_m:.3f} m)"
            drop = default_drop_m
    # the hand body is widest along the jaws' closing direction: principal axis of its lower part in plan view
    tip_z = ee["z"] - drop
    body = (valid & (np.abs(world[..., 0] - ee["x"]) < 0.08) & (np.abs(world[..., 1] - ee["y"]) < 0.14)
            & (world[..., 2] > tip_z + body_band_m[0]) & (world[..., 2] < tip_z + body_band_m[1]))
    xy = world[body][:, :2]
    if len(xy) >= 50:
        evals, evecs = np.linalg.eigh(np.cov((xy - xy.mean(0)).T))
        ax = evecs[:, 1]
        ev += f"; hand {np.sqrt(evals[1]) * 4000:.0f} mm wide along yaw {np.degrees(np.arctan2(ax[1], ax[0])):.0f} deg"
    else:
        ax = np.array([0.0, 1.0])
        ev += "; hand body not seen, closing axis assumed along y"
    log.info("hand", extra={"data": {"tip_drop_m": drop, "n": n, "close_axis": ax.tolist(), "n_body": int(len(xy))}})
    return {"tip_drop_m": drop, "close_axis": {"x": float(ax[0]), "y": float(ax[1]), "z": 0.0}, "n_points": n,
            "evidence": ev}
