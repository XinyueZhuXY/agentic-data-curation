"""Find the desk caddy in the scene camera by height above the table and size - no prompt.

``locating-fixture-faces`` needs a work volume that holds one fixture and keeps
the table, the walls and the robot out. This node derives that volume from the
same camera instead of writing it down: depth points between ``band`` above the
fitted table are grouped into connected blobs on a horizontal grid, and the
blob whose footprint is the caddy's (``length_range_m`` long,
``width_range_m`` deep) is boxed with a small margin. The scene camera frame is
handed on so the face fit uses exactly the frame that was segmented.
"""

from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.ndimage import label, uniform_filter1d
from scipy.spatial.transform import Rotation


class Output(TypedDict):
    route: str
    frame: dict[str, Any]
    work_volume: list
    table_z: float
    extent_m: list
    candidates: list
    evidence: str


def _world_points(frame: dict[str, Any], max_range: float = 2.5) -> np.ndarray:
    depth = np.asarray(frame["depth"], dtype=np.float64)
    if depth.ndim == 3:
        depth = depth[..., 0]
    k = np.asarray(frame["intrinsics"], dtype=np.float64)
    h, w = depth.shape
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    valid = np.isfinite(depth) & (depth > 0.02) & (depth < max_range)
    z = depth[valid]
    cam = np.stack([(us[valid] - k[0, 2]) * z / k[0, 0], (vs[valid] - k[1, 2]) * z / k[1, 1], z], axis=-1)
    rot, pos = frame["pose"]["rotation"], frame["pose"]["position"]
    r = Rotation.from_quat([rot["x"], rot["y"], rot["z"], rot["w"]]).as_matrix()
    return cam @ r.T + np.array([pos["x"], pos["y"], pos["z"]])


def _support_height(points: np.ndarray) -> float:
    h = points[:, 2]
    lo, hi = np.percentile(h, 0.5), np.percentile(h, 99.5)
    counts, edges = np.histogram(h, bins=max(3, int((hi - lo) / 0.002)), range=(lo, hi))
    smooth = uniform_filter1d(counts.astype(float), 3)
    i = int(np.nonzero(smooth >= 0.3 * smooth.max())[0][0])
    while i + 1 < len(smooth) and smooth[i + 1] >= smooth[i]:
        i += 1
    seed = 0.5 * (edges[i] + edges[i + 1])
    return float(np.median(h[np.abs(h - seed) < 0.006]))


def run(
    ctx: NodeContext,
    cameras: list,
    camera_name: str = "agentview",
    band: Any = (0.02, 0.19),
    length_range_m: Any = (0.36, 0.50),
    width_range_m: Any = (0.08, 0.22),
    cell_m: float = 0.006,
    margin_m: float = 0.02,
    min_points: int = 500,
) -> Output:
    cams = list(cameras.values()) if isinstance(cameras, dict) else list(cameras or [])
    frame = next((c for c in cams if c.get("name") == camera_name), None)
    if frame is None:
        return _none(f"no camera named {camera_name!r}", [], {})
    pts = _world_points(frame)
    table_z = _support_height(pts[pts[:, 2] < np.percentile(pts[:, 2], 90)])
    height = pts[:, 2] - table_z
    sel = pts[(height >= band[0]) & (height <= band[1])]
    if len(sel) < min_points:
        return _none(f"{len(sel)} points above the table", [], frame)
    ij = np.floor(sel[:, :2] / cell_m).astype(int)
    ij -= ij.min(axis=0)
    counts = np.zeros(ij.max(axis=0) + 1, dtype=int)
    np.add.at(counts, (ij[:, 0], ij[:, 1]), 1)
    lab, n = label(counts >= 2, structure=np.ones((3, 3), dtype=bool))
    per_point = lab[ij[:, 0], ij[:, 1]]
    cands = []
    for k in range(1, n + 1):
        p = sel[per_point == k]
        if len(p) < min_points:
            continue
        lo, hi = np.percentile(p, 0.3, axis=0), np.percentile(p, 99.7, axis=0)
        ext = hi[:2] - lo[:2]
        cands.append({"n": int(len(p)), "lo": lo, "hi": hi, "long": float(ext.max()), "short": float(ext.min())})
    summary = [{"n": c["n"], "long_m": c["long"], "short_m": c["short"],
                "center": [float(v) for v in 0.5 * (c["lo"][:2] + c["hi"][:2])]} for c in cands]
    ok = [c for c in cands if length_range_m[0] <= c["long"] <= length_range_m[1]
          and width_range_m[0] <= c["short"] <= width_range_m[1]]
    if not ok:
        return _none(f"no caddy-sized blob among {len(cands)} candidate(s)", summary, frame)
    best = max(ok, key=lambda c: c["n"])
    lo, hi = best["lo"], best["hi"]
    volume = [[float(lo[0] - margin_m), float(hi[0] + margin_m)],
              [float(lo[1] - margin_m), float(hi[1] + margin_m)],
              [float(table_z + 0.01), float(table_z + band[1] + 0.03)]]
    return {"route": "found", "frame": frame, "work_volume": volume, "table_z": float(table_z),
            "extent_m": [best["long"], best["short"]], "candidates": summary,
            "evidence": (f"caddy blob {best['long'] * 1000:.0f} x {best['short'] * 1000:.0f} mm, {best['n']} points; "
                         f"work volume {np.round(volume, 3).tolist()}")}


def _none(why: str, summary: list, frame: dict) -> Output:
    return {"route": "not_found", "frame": frame, "work_volume": [], "table_z": 0.0, "extent_m": [],
            "candidates": summary, "evidence": why}
