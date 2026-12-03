"""Find the alphabet soup can, the tomato sauce can and the basket by height.

``perceiving-objects-by-height``' ``perceive_by_height`` (support plane,
height band, connected blobs) adapted to pick out three named things in one
pass of the fixed scene camera, with no detector or VLM deployed: every valid depth pixel
of the fixed scene camera gets its height above the fitted table plane, pixels
standing on the table are grouped into 8-connected blobs, and blobs are told
apart by their measured shape and colour:

* a can is a blob whose top stands 6-12 cm above the table and whose footprint
  is can-sized; its axis is the centroid of its top cap (the disc the elevated
  camera sees whole, so it is not biased toward the camera the way the
  visible side wall is);
* of the two cans, the one whose label is mostly blue is the alphabet soup
  and the one whose label is mostly red/green is the tomato sauce;
* the basket is the tallest large blob (rim 12-18 cm). Its far and right
  walls are seen from inside or cut by the image edge, so its centre is
  placed from the two outer faces the camera sees square - the near wall
  (largest x) and the left wall (smallest y) - and how far those rendered
  faces stand from the basket centre.

Returns OBBs (centre, half extents, wxyz orientation) in the camera/robot
frame, plus masks, and ``route`` = found / not_found.
"""

import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.ndimage import binary_opening, label, uniform_filter1d
from scipy.spatial.transform import Rotation

logger = logging.getLogger(__name__)

# Where the basket's rendered (wicker) near and left faces stand from its centre.
# The collision boxes the briefing lists stop at ~0.075-0.085 m; the visual
# mesh flares past them, measured in this camera at 0.080 m (near, +x) and
# 0.086 m (left, -y).
BASKET_NEAR_FACE_X = 0.0801
BASKET_LEFT_FACE_Y = 0.0859
CAN_RADIUS = 0.031


class Output(TypedDict):
    route: str
    soup_obb: dict
    sauce_obb: dict
    basket_obb: dict
    soup_mask: Any
    sauce_mask: Any
    basket_mask: Any
    table_z: float
    evidence: str
    candidates: list


def _pose_matrix(pose: dict[str, Any]) -> np.ndarray:
    rot, pos = pose["rotation"], pose["position"]
    mat = np.eye(4)
    mat[:3, :3] = Rotation.from_quat([rot["x"], rot["y"], rot["z"], rot["w"]]).as_matrix()
    mat[:3, 3] = [pos["x"], pos["y"], pos["z"]]
    return mat


def _pixel_points(frame: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    depth = np.asarray(frame["depth"], dtype=np.float64)
    k = np.asarray(frame["intrinsics"], dtype=np.float64)
    h, w = depth.shape
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    valid = np.isfinite(depth) & (depth > 0)
    z = np.where(valid, depth, 0.0)
    cam = np.stack([(us - k[0, 2]) * z / k[0, 0], (vs - k[1, 2]) * z / k[1, 1], z], axis=-1)
    m = _pose_matrix(frame["pose"])
    return cam @ m[:3, :3].T + m[:3, 3], valid


def _fit_plane(points: np.ndarray, up: np.ndarray, inlier_m: float = 0.004):
    """Lowest strong height peak + trimmed SVD (perceiving-support-surfaces)."""
    if len(points) < 30:
        return None
    h = points @ up
    lo, hi = np.percentile(h, 0.5), np.percentile(h, 99.5)
    counts, edges = np.histogram(h, bins=max(3, int((hi - lo) / 0.002)), range=(lo, hi))
    smooth = uniform_filter1d(counts.astype(float), 3)
    i = int(np.nonzero(smooth >= 0.3 * smooth.max())[0][0])
    while i + 1 < len(smooth) and smooth[i + 1] >= smooth[i]:
        i += 1
    seed = 0.5 * (edges[i] + edges[i + 1])
    sel = np.abs(h - seed) < max(0.015, 4 * inlier_m)
    p0, n = None, up
    for _ in range(6):
        if sel.sum() < 30:
            return None
        p0 = points[sel].mean(axis=0)
        _, _, vt = np.linalg.svd(points[sel] - p0, full_matrices=False)
        n = vt[2] if vt[2] @ up > 0 else -vt[2]
        r = (points - p0) @ n
        new = np.abs(r) < max(inlier_m, 2.5 * 1.4826 * np.median(np.abs(r[sel])))
        if np.array_equal(new, sel):
            break
        sel = new
    return p0, n


def _v3(a) -> dict[str, float]:
    return {"x": float(a[0]), "y": float(a[1]), "z": float(a[2])}


def _obb(center_xy, table_z: float, half_xy, top_h: float) -> dict[str, Any]:
    return {
        "center": _v3([center_xy[0], center_xy[1], table_z + 0.5 * top_h]),
        "extent": _v3([half_xy[0], half_xy[1], 0.5 * top_h]),
        "orientation": {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0},
    }


def run(
    ctx: NodeContext,
    cameras: list,
    camera_name: str = "agentview",
    work_x: tuple = (0.2, 0.85),
    work_y: tuple = (-0.45, 0.45),
    min_height_m: float = 0.012,
    max_height_m: float = 0.25,
    min_points: int = 300,
) -> Output:
    cams = list(cameras.values()) if isinstance(cameras, dict) else list(cameras or [])
    cam = next((c for c in cams if c.get("name") == camera_name), None)
    if cam is None:
        return _none(f"no camera frame named {camera_name!r}")
    world, valid = _pixel_points(cam)
    rgb = np.asarray(cam["rgb"], dtype=np.float64)[..., :3]
    up = np.array([0.0, 0.0, 1.0])
    inside = valid & (world[..., 0] > work_x[0]) & (world[..., 0] < work_x[1]) & \
        (world[..., 1] > work_y[0]) & (world[..., 1] < work_y[1])
    fit = _fit_plane(world[inside & (world[..., 2] < 0.2)][::3], up)
    if fit is None:
        return _none("no support surface could be fitted")
    p0, n = fit
    height = np.where(valid, (world - p0) @ n, np.nan)
    table_z = float(p0[2])
    band = inside & (height >= min_height_m) & (height <= max_height_m)
    band = binary_opening(band, iterations=1)
    labels, n_lab = label(band, structure=np.ones((3, 3), dtype=bool))

    cands = []
    for lab in range(1, n_lab + 1):
        m = labels == lab
        npx = int(m.sum())
        if npx < min_points:
            continue
        hb = height[m]
        pts = world[m]
        bottom = float(np.percentile(hb, 2))
        top = float(np.percentile(hb, 99))
        if bottom > 0.03:
            continue  # not standing on the table (the hand, a held object)
        c = rgb[m]
        r, g, b = c[:, 0], c[:, 1], c[:, 2]
        red = float(((r > g + 40) & (r > b + 40)).mean())
        blue = float((b > r + 15).mean())
        span_x = float(np.percentile(pts[:, 0], 99) - np.percentile(pts[:, 0], 1))
        span_y = float(np.percentile(pts[:, 1], 99) - np.percentile(pts[:, 1], 1))
        cap = m & (height > top - 0.012)
        cap_xy = world[cap][:, :2].mean(axis=0)
        cands.append({"label": lab, "n": npx, "top": top, "bottom": bottom, "red": red, "blue": blue,
                      "span_x": span_x, "span_y": span_y, "cap_xy": cap_xy, "mask": m,
                      "x_hi": float(np.percentile(pts[:, 0], 99.5)),
                      "y_lo": float(np.percentile(pts[:, 1], 0.5))})
    summary = [{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in c.items() if k != "mask"}
               for c in cands]

    cans = [c for c in cands if 0.06 <= c["top"] <= 0.12 and 0.04 <= c["span_x"] <= 0.11
            and 0.04 <= c["span_y"] <= 0.11]
    baskets = [c for c in cands if 0.11 <= c["top"] <= 0.20 and c["n"] > 4000]
    if len(cans) < 2 or not baskets:
        return _none(f"{len(cans)} can-shaped and {len(baskets)} basket-shaped blob(s) "
                     f"among {len(cands)} candidate(s)", summary)
    # The alphabet soup label is blue, the tomato sauce label red / green.
    by_blue = sorted(cans, key=lambda c: c["blue"] - c["red"])
    soup, sauce = by_blue[-1], by_blue[0]
    if soup["blue"] - soup["red"] <= sauce["blue"] - sauce["red"] + 0.05:
        return _none("the two cans are not told apart by label colour", summary)
    basket = max(baskets, key=lambda c: c["n"])
    basket_xy = np.array([basket["x_hi"] - BASKET_NEAR_FACE_X, basket["y_lo"] + BASKET_LEFT_FACE_Y])

    out_soup = _obb(soup["cap_xy"], table_z, (CAN_RADIUS, CAN_RADIUS), soup["top"])
    out_sauce = _obb(sauce["cap_xy"], table_z, (CAN_RADIUS, CAN_RADIUS), sauce["top"])
    out_basket = _obb(basket_xy, table_z, (BASKET_NEAR_FACE_X, BASKET_LEFT_FACE_Y), basket["top"])
    evidence = (f"table z {table_z:.4f}; soup at ({soup['cap_xy'][0]:.3f}, {soup['cap_xy'][1]:.3f}) "
                f"top {soup['top'] * 1000:.0f} mm blue {soup['blue']:.2f}; sauce at "
                f"({sauce['cap_xy'][0]:.3f}, {sauce['cap_xy'][1]:.3f}) top {sauce['top'] * 1000:.0f} mm "
                f"red {sauce['red']:.2f}; basket at ({basket_xy[0]:.3f}, {basket_xy[1]:.3f}) "
                f"rim {basket['top'] * 1000:.0f} mm")
    logger.info("perceived", extra={"data": {"evidence": evidence, "candidates": summary}})
    return {"route": "found", "soup_obb": out_soup, "sauce_obb": out_sauce, "basket_obb": out_basket,
            "soup_mask": soup["mask"], "sauce_mask": sauce["mask"], "basket_mask": basket["mask"],
            "table_z": table_z, "evidence": evidence, "candidates": summary}


def _none(why: str, summary: list | None = None) -> Output:
    logger.info("not found", extra={"data": {"why": why, "candidates": summary or []}})
    return {"route": "not_found", "soup_obb": {}, "sauce_obb": {}, "basket_obb": {}, "soup_mask": None,
            "sauce_mask": None, "basket_mask": None, "table_z": 0.0, "evidence": why,
            "candidates": summary or []}
