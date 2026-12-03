"""perceiving-objects-by-height perceive_by_height, adapted to this scene.

Find the basket, the cream cheese box and the alphabet soup can by height above the table.

Adapted from ``perceiving-objects-by-height``: every valid agentview depth pixel
is lifted to the robot-base frame, the support plane is fitted from the lowest
strong height peak, and pixels standing on it are grouped - here on a 2-D
grid of the table (x, y) instead of in the image, so two cans that touch in the
image but stand apart on the table stay separate. Each group is described by
its footprint, its top height and its colour, then named by geometry:

- the basket: the one group whose footprint is wider than ``basket_min_m``;
  its x centre and half-size come from its rim (the top band of its points),
  its y centre from its near outer face (``basket_near_face_m`` in from it -
  measured on this basket model: the face-to-centre distance is the same
  86 mm in every development scene) because the far side leaves the image;
- cans: groups whose top stands ``can_top_m`` above the table; the centre is
  the centroid of the lid (the top band), which the camera sees whole from
  above, so the near-side bias of a side-on cloud does not enter;
- the cream cheese box: a flat group (top ``flat_top_m``) the size of the box;
  its yaw comes from the principal axis of its top face.

The alphabet soup is the can whose surface is bluest (mean B - R); the other
can (tomato sauce, red) is reported as an obstacle only. Two cans that touch in
the cloud are split by 2-means on their lid points.
"""

import json
import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.ndimage import binary_dilation, label, uniform_filter1d
from scipy.spatial.transform import Rotation

logger = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    cheese_obb: dict
    soup_obb: dict
    basket_obb: dict
    obstacles: list
    obstacles_json: str
    surface_z: float
    groups: list
    evidence: str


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


def _fit_plane(points: np.ndarray, inlier_m: float = 0.004) -> tuple[np.ndarray, np.ndarray] | None:
    """Same support fit as perceiving-support-surfaces (lowest strong height peak, trimmed SVD)."""
    up = np.array([0.0, 0.0, 1.0])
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
    sel = np.abs(h - seed) < 0.015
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


def _obb(cx: float, cy: float, z_lo: float, z_hi: float, hx: float, hy: float, yaw: float) -> dict[str, Any]:
    x, y, z, w = Rotation.from_euler("z", yaw).as_quat()
    return {
        "center": {"x": float(cx), "y": float(cy), "z": float(0.5 * (z_lo + z_hi))},
        "extent": {"x": float(hx), "y": float(hy), "z": float(0.5 * (z_hi - z_lo))},
        "orientation": {"w": float(w), "x": float(x), "y": float(y), "z": float(z)},
    }


def _footprint(xy: np.ndarray) -> tuple[np.ndarray, float, float, float]:
    """Centre, half-length, half-width and yaw (long axis) of a set of table points."""
    c = xy.mean(axis=0)
    cov = np.cov((xy - c).T) if len(xy) > 2 else np.eye(2)
    _, evecs = np.linalg.eigh(cov)
    major = evecs[:, 1]
    minor = np.array([-major[1], major[0]])
    a = (xy - c) @ major
    b = (xy - c) @ minor
    a_lo, a_hi = np.percentile(a, [2, 98])
    b_lo, b_hi = np.percentile(b, [2, 98])
    mid = c + major * 0.5 * (a_lo + a_hi) + minor * 0.5 * (b_lo + b_hi)
    yaw = float(np.arctan2(major[1], major[0]))
    return mid, 0.5 * float(a_hi - a_lo), 0.5 * float(b_hi - b_lo), yaw


def _split_merged_cans(groups: list, can_top_m: list, basket_min_m: float) -> list:
    """Two cans standing close can touch in the cloud: split a can-tall group
    that is too long for one can into two by 2-means on its lid points."""
    out = []
    for g in groups:
        if not (can_top_m[0] <= g["top"] <= can_top_m[1] and 0.085 < 2 * g["hl"] <= 0.17):
            out.append(g)
            continue
        lid = g["h"] >= g["top"] - 0.012
        xy = g["pts"][:, :2]
        d = np.array([np.cos(g["yaw"]), np.sin(g["yaw"])])
        cents = np.stack([g["mid"] - 0.5 * g["hl"] * d, g["mid"] + 0.5 * g["hl"] * d])
        for _ in range(15):
            a = np.argmin(np.linalg.norm(xy[lid][:, None, :] - cents[None], axis=-1), axis=1)
            cents = np.stack([xy[lid][a == k].mean(axis=0) if np.any(a == k) else cents[k] for k in range(2)])
        a_all = np.argmin(np.linalg.norm(xy[:, None, :] - cents[None], axis=-1), axis=1)
        for k in range(2):
            m = a_all == k
            if m.sum() < 30:
                continue
            gp, gh, gc = g["pts"][m], g["h"][m], g["col"][m]
            mid, hl, hw, yaw = _footprint(gp[:, :2])
            out.append({"pts": gp, "h": gh, "col": gc, "top": float(np.percentile(gh, 98)), "mid": mid,
                        "hl": hl, "hw": hw, "yaw": yaw, "n": int(m.sum()),
                        "blue": float(np.mean(gc[:, 2] - gc[:, 0])), "split": True})
    return out


def run(
    ctx: NodeContext,
    cameras: Any,
    camera_name: str = "agentview",
    roi_x: list | None = None,
    roi_y: list | None = None,
    min_height_m: float = 0.006,
    max_height_m: float = 0.22,
    cell_m: float = 0.004,
    min_cells: int = 12,
    basket_min_m: float = 0.12,
    basket_near_face_m: float = 0.086,
    can_top_m: list | None = None,
    flat_top_m: list | None = None,
    require: list | None = None,
) -> Output:
    roi_x = roi_x or [0.2, 0.95]
    roi_y = roi_y or [-0.5, 0.5]
    can_top_m = can_top_m or [0.045, 0.11]
    flat_top_m = flat_top_m or [0.010, 0.040]
    require = require if require is not None else ["cheese", "soup", "basket"]
    if isinstance(cameras, dict):
        cameras = list(cameras.values())
    cam = next((c for c in cameras or [] if c.get("name") == camera_name), None)
    if cam is None:
        raise RuntimeError(f"no camera frame named {camera_name!r}")
    world, valid = _pixel_points(cam)
    rgb = np.asarray(cam["rgb"], dtype=np.float64)
    inside = valid & (world[..., 0] > roi_x[0]) & (world[..., 0] < roi_x[1]) & \
        (world[..., 1] > roi_y[0]) & (world[..., 1] < roi_y[1])
    fit = _fit_plane(world[inside][::3])
    if fit is None:
        raise RuntimeError("no support surface: too few depth points in the work volume")
    p0, n = fit
    height = (world - p0) @ n
    sel = inside & (height >= min_height_m) & (height <= max_height_m)
    pts, hts, cols = world[sel], height[sel], rgb[sel]
    surface_z = float(p0[2])
    # Group on a grid of the table, not in the image.
    ix = np.floor((pts[:, 0] - roi_x[0]) / cell_m).astype(int)
    iy = np.floor((pts[:, 1] - roi_y[0]) / cell_m).astype(int)
    nx = int((roi_x[1] - roi_x[0]) / cell_m) + 1
    ny = int((roi_y[1] - roi_y[0]) / cell_m) + 1
    occ = np.zeros((nx, ny), dtype=np.int32)
    np.add.at(occ, (ix, iy), 1)
    grid = occ >= 1
    grid = binary_dilation(grid, iterations=1) & grid | (occ >= 2)
    labels, n_lab = label(grid, structure=np.ones((3, 3), dtype=bool))
    point_label = labels[ix, iy]
    groups = []
    for lab in range(1, n_lab + 1):
        m = point_label == lab
        if int((labels == lab).sum()) < min_cells:
            continue
        gp, gh, gc = pts[m], hts[m], cols[m]
        top = float(np.percentile(gh, 98))
        mid, hl, hw, yaw = _footprint(gp[:, :2])
        groups.append({"pts": gp, "h": gh, "col": gc, "top": top, "mid": mid, "hl": hl, "hw": hw,
                       "yaw": yaw, "n": int(m.sum()),
                       "blue": float(np.mean(gc[:, 2] - gc[:, 0]))})
    groups = _split_merged_cans(groups, can_top_m, basket_min_m)
    summary = [{"center": [round(float(g["mid"][0]), 4), round(float(g["mid"][1]), 4)],
                "top_m": round(g["top"], 4), "half_len": round(g["hl"], 4), "half_wid": round(g["hw"], 4),
                "n": g["n"], "blue": round(g["blue"], 1)} for g in groups]

    baskets = [g for g in groups if 2 * g["hl"] > basket_min_m and g["top"] > can_top_m[1]]
    cans = [g for g in groups if can_top_m[0] <= g["top"] <= can_top_m[1] and 2 * g["hl"] <= 0.09]
    flats = [g for g in groups if flat_top_m[0] <= g["top"] <= flat_top_m[1]
             and 0.06 <= 2 * g["hl"] <= 0.12 and 0.025 <= 2 * g["hw"] <= 0.07]

    out: dict[str, Any] = {"route": "found", "cheese_obb": {}, "soup_obb": {}, "basket_obb": {},
                           "obstacles": [], "surface_z": surface_z, "groups": summary}
    notes = []
    if baskets:
        b = max(baskets, key=lambda g: g["n"])
        rim = b["pts"][b["h"] >= b["top"] - 0.03]
        lo = np.percentile(rim[:, :2], 1, axis=0)
        hi = np.percentile(rim[:, :2], 99, axis=0)
        c = 0.5 * (lo + hi)
        # The far (+y) side of the basket runs off the right edge of the
        # agentview image, so the rim's y extent is cut short and its midpoint
        # sits a centimetre or two toward the camera's side. The near (-y)
        # outer face is always seen whole (the camera looks at it from y = 0),
        # and the basket's centre lies basket_near_face_m in from it.
        c[1] = lo[1] + basket_near_face_m
        out["basket_obb"] = _obb(c[0], c[1], surface_z, surface_z + b["top"],
                                 0.5 * (hi[0] - lo[0]), basket_near_face_m, 0.0)
        notes.append(f"basket at ({c[0]:.3f}, {c[1]:.3f}) rim {b['top'] * 1000:.0f} mm, "
                     f"{(hi[0] - lo[0]) * 1000:.0f} x {(hi[1] - lo[1]) * 1000:.0f} mm")
    if cans:
        soup = max(cans, key=lambda g: g["blue"])
        lid = soup["pts"][soup["h"] >= soup["top"] - 0.008]
        c = lid[:, :2].mean(axis=0)
        r = 0.031
        out["soup_obb"] = _obb(c[0], c[1], surface_z, surface_z + soup["top"], r, r, 0.0)
        notes.append(f"soup can at ({c[0]:.3f}, {c[1]:.3f}) top {soup['top'] * 1000:.0f} mm, blue {soup['blue']:.0f}")
        for g in cans:
            if g is not soup:
                lid = g["pts"][g["h"] >= g["top"] - 0.008]
                oc = lid[:, :2].mean(axis=0)
                out["obstacles"].append({"x": float(oc[0]), "y": float(oc[1]), "r": 0.033,
                                         "top": float(surface_z + g["top"])})
    if flats:
        ch = min(flats, key=lambda g: abs(2 * g["hl"] - 0.081) + abs(2 * g["hw"] - 0.043))
        face = ch["pts"][ch["h"] >= ch["top"] - 0.006]
        mid, hl, hw, yaw = _footprint(face[:, :2]) if len(face) > 20 else (ch["mid"], ch["hl"], ch["hw"], ch["yaw"])
        out["cheese_obb"] = _obb(mid[0], mid[1], surface_z, surface_z + ch["top"], hl, hw, yaw)
        notes.append(f"cheese box at ({mid[0]:.3f}, {mid[1]:.3f}) top {ch['top'] * 1000:.0f} mm, "
                     f"{2 * hl * 1000:.0f} x {2 * hw * 1000:.0f} mm, yaw {np.degrees(yaw):.0f} deg")
    out["obstacles_json"] = json.dumps(out["obstacles"])
    missing = [k for k in require if not out[f"{k}_obb"]]
    out["evidence"] = "; ".join(notes) + f"; surface z {surface_z:.4f}; {len(groups)} groups"
    logger.info("perceive_scene", extra={"data": {"evidence": out["evidence"], "groups": summary}})
    if missing:
        raise RuntimeError(f"perception missing {missing}: {out['evidence']}; groups={summary}")
    return out  # type: ignore[return-value]
