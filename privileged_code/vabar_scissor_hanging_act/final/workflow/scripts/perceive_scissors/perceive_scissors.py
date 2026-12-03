"""Locate the scissors lying on the bench from the overhead RGB-D view.

Grounding-DINO proposes the scissors box, SAM3 segments it, the mask is
back-projected through calibrated depth, and planar geometry recovers:
  * the long axis and which end carries the handle bows (the wide end),
  * the two bow apertures (enclosed empty regions of the top-view occupancy),
  * a blade grasp point just below the pivot, on the long axis.
Nothing here reads simulator state; the table height comes from the depth ring
around the detection.
"""
import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext

log = logging.getLogger(__name__)


class Output(TypedDict):
    grasp_point: dict[str, float]
    handle_dir: dict[str, float]
    tip_point: dict[str, float]
    bow_a: dict[str, float]
    bow_b: dict[str, float]
    table_z: float
    top_z: float
    length_m: float
    bow_source: str


def _camera(cameras: Any, name: str) -> dict[str, Any]:
    if isinstance(cameras, dict):
        cameras = list(cameras.values())
    for cam in cameras:
        if cam.get("name") == name:
            return cam
    raise ValueError(f"no camera named {name!r}")


def _points(ctx: NodeContext, cam: dict[str, Any], mask: np.ndarray) -> np.ndarray:
    pts = ctx.tool("geometry.mask_to_world_points", mask=mask.astype(np.uint8), depth=cam["depth"],
                   intrinsics=cam["intrinsics"], camera_pose=cam["pose"])["points"]
    p = np.asarray(pts["points"] if isinstance(pts, dict) else pts, dtype=np.float64).reshape(-1, 3)
    return p[np.isfinite(p).all(1)]


def _holes(s: np.ndarray, t: np.ndarray, cell: float = 0.002):
    """Enclosed empty regions of a 2D occupancy grid in (s, t)."""
    from scipy import ndimage  # noqa: PLC0415
    s0, t0 = s.min() - 3 * cell, t.min() - 3 * cell
    ns = int((s.max() - s0) / cell) + 4
    nt = int((t.max() - t0) / cell) + 4
    occ = np.zeros((ns, nt), bool)
    occ[((s - s0) / cell).astype(int), ((t - t0) / cell).astype(int)] = True
    occ = ndimage.binary_closing(occ, iterations=1)
    empty = ~occ
    lab, n = ndimage.label(empty)
    border = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))) - {0}
    out = []
    for k in range(1, n + 1):
        if k in border:
            continue
        idx = np.argwhere(lab == k)
        if len(idx) < 12:  # < ~0.5 cm^2
            continue
        cs = s0 + (idx[:, 0].mean() + 0.5) * cell
        ct = t0 + (idx[:, 1].mean() + 0.5) * cell
        out.append((len(idx) * cell * cell, cs, ct, np.ptp(idx[:, 0]) * cell, np.ptp(idx[:, 1]) * cell))
    return out


def run(ctx: NodeContext, cameras: Any, camera_name: str = "overhead",
        grasp_from_handle_end_m: float = 0.095, bow_from_handle_end_m: float = 0.036,
        bow_lateral_m: float = 0.022) -> Output:
    cam = _camera(cameras, camera_name)
    rgb = np.asarray(cam["rgb"])
    H, W = rgb.shape[:2]
    dets = ctx.tool("grounding-dino.detect", image=rgb, query="scissors", box_threshold=0.25,
                    text_threshold=0.25)["detections"]
    cands = []
    for d in dets[:6]:
        b = d["box"]
        area = (float(b["x2"]) - float(b["x1"])) * (float(b["y2"]) - float(b["y1"]))
        if "scissor" not in str(d.get("label", "")).lower() or area > 0.05 * H * W:
            continue
        cands.append((float(d.get("score", 0.0)), b))
    if not cands:
        raise ValueError(f"no scissors detection in {camera_name}: {[(d.get('label'), d.get('score')) for d in dets[:6]]}")
    score, box = max(cands, key=lambda c: c[0])
    seg = ctx.tool("sam3.segment_box", image=rgb, box=box)
    if not seg["masks"]:
        raise ValueError("SAM3 returned no scissors mask")
    mask = np.asarray(seg["masks"][0]).astype(bool)
    # Table height: depth ring around the box, outside the mask.
    x1, y1, x2, y2 = (int(round(float(box[k]))) for k in ("x1", "y1", "x2", "y2"))
    ring = np.zeros((H, W), bool)
    ring[max(0, y1 - 25):min(H, y2 + 25), max(0, x1 - 25):min(W, x2 + 25)] = True
    ring[max(0, y1 - 4):min(H, y2 + 4), max(0, x1 - 4):min(W, x2 + 4)] = False
    table_z = float(np.median(_points(ctx, cam, ring)[:, 2]))
    # Use the whole (slightly padded) box so the bows' rims are complete; keep
    # what stands above the table.
    boxm = np.zeros((H, W), bool)
    boxm[max(0, y1 - 3):min(H, y2 + 3), max(0, x1 - 3):min(W, x2 + 3)] = True
    p = _points(ctx, cam, boxm | mask)
    p = p[(p[:, 2] > table_z + 0.003) & (p[:, 2] < table_z + 0.03)]
    if len(p) < 200:
        raise ValueError(f"scissors cloud too small: {len(p)} points above table z={table_z:.3f}")
    xy = p[:, :2]
    c = np.median(xy, 0)
    u, sv, vt = np.linalg.svd(xy - c, full_matrices=False)
    a = vt[0] / np.linalg.norm(vt[0])
    proj = (xy - c) @ a
    perp = (xy - c) @ np.array([-a[1], a[0]])
    lo, hi = np.percentile(proj, [0.5, 99.5])
    length = float(hi - lo)
    if not (0.10 <= length <= 0.22):
        raise ValueError(f"scissors length {length:.3f} m outside 0.10-0.22")
    mid = 0.5 * (lo + hi)
    wpos = np.ptp(perp[proj > mid]) if np.any(proj > mid) else 0.0
    wneg = np.ptp(perp[proj < mid]) if np.any(proj < mid) else 0.0
    h = a if wpos > wneg else -a
    s = (xy - c) @ h                       # along handle direction
    t = (xy - c) @ np.array([-h[1], h[0]])  # lateral (left of h)
    s_end = float(np.percentile(s, 99.5))
    # grasp point on the axis below the pivot
    sg = s_end - grasp_from_handle_end_m
    near = np.abs(s - sg) < 0.005
    if near.sum() < 10:
        raise ValueError("no blade points at the grasp station")
    tg = float(np.median(t[near]))
    gz = float(np.percentile(p[near, 2], 90))
    gxy = c + sg * h + tg * np.array([-h[1], h[0]])
    # bow apertures from the handle region
    hand = s > s_end - 0.085
    holes = _holes(s[hand], t[hand])
    holes = [hh for hh in holes if 0.0002 < hh[0] < 0.0025 and s_end - 0.07 < hh[1] < s_end - 0.005]
    bows = []
    source = "template"
    left = [hh for hh in holes if hh[2] > tg]
    right = [hh for hh in holes if hh[2] < tg]
    template = [(s_end - bow_from_handle_end_m, tg + bow_lateral_m), (s_end - bow_from_handle_end_m, tg - bow_lateral_m)]
    if left and right:
        lb = max(left, key=lambda q: q[0]); rb = max(right, key=lambda q: q[0])
        meas = [(lb[1], lb[2]), (rb[1], rb[2])]
        if all(np.hypot(m[0] - tt[0], m[1] - tt[1]) < 0.012 for m, tt in zip(meas, template)):
            template = meas
            source = "holes"
    bz = float(np.percentile(p[hand, 2], 50))
    for (bs, bt) in template:
        bxy = c + bs * h + bt * np.array([-h[1], h[0]])
        bows.append({"x": float(bxy[0]), "y": float(bxy[1]), "z": bz})
    s_tip = float(np.percentile(s, 0.5))
    txy = c + s_tip * h
    out: Output = {
        "tip_point": {"x": float(txy[0]), "y": float(txy[1]), "z": float(table_z)},
        "grasp_point": {"x": float(gxy[0]), "y": float(gxy[1]), "z": gz},
        "handle_dir": {"x": float(h[0]), "y": float(h[1]), "z": 0.0},
        "bow_a": bows[0],
        "bow_b": bows[1],
        "table_z": table_z,
        "top_z": float(np.percentile(p[:, 2], 98)),
        "length_m": length,
        "bow_source": source,
    }
    log.info("scissors", extra={"data": {**out, "score": score, "holes": [list(map(float, hh)) for hh in holes],
                                         "n": int(len(p)), "widths": [float(wpos), float(wneg)]}})
    return out
