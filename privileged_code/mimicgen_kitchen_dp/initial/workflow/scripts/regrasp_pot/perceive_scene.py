"""Find the kitchen's fixtures and objects in one calibrated RGB-D frame.

Every pixel is back-projected to the robot-base frame; the table is the
dominant white plane, and each item is a colour class inside a height band
above it, grouped on a top-down occupancy grid so that touching image
regions that are apart in 3D stay apart:

- serving region: the red mat, lying on the table
- stove: the largest grey plate 6-30 mm above the table (axis-aligned)
- switch: the grey paddle and pad 35-120 mm above the table, away from the pot
- pot: the blue-grey pot; its two handles are the only pot points above the rim
- bread: the orange block; its top face gives centre, height and long axis
"""

from typing import Any

import numpy as np
from scipy.ndimage import label
from scipy.spatial.transform import Rotation

POT_RIM_M = 0.0675  # rim height above the pot's floor plane
POT_HANDLE_OFFSET_M = 0.06  # handle centre from pot centre, along the pot's local y


def back_project(frame: dict[str, Any]) -> np.ndarray:
    depth = np.asarray(frame["depth"], dtype=np.float64)
    k = np.asarray(frame["intrinsics"], dtype=np.float64)
    h, w = depth.shape
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    cam = np.stack([(us - k[0, 2]) * depth / k[0, 0], (vs - k[1, 2]) * depth / k[1, 1], depth], axis=-1)
    r, p = frame["pose"]["rotation"], frame["pose"]["position"]
    rot = Rotation.from_quat([r["x"], r["y"], r["z"], r["w"]]).as_matrix()
    return cam @ rot.T + np.array([p["x"], p["y"], p["z"]])


def grid_blobs(xy: np.ndarray, cell: float = 0.006) -> tuple[np.ndarray, int]:
    """Label points by connected component of their top-down occupancy grid."""
    if len(xy) == 0:
        return np.zeros(0, int), 0
    lo = xy.min(axis=0)
    ij = np.floor((xy - lo) / cell).astype(int)
    occ = np.zeros(ij.max(axis=0) + 1, dtype=bool)
    occ[ij[:, 0], ij[:, 1]] = True
    lab, n = label(occ, structure=np.ones((3, 3), dtype=bool))
    return lab[ij[:, 0], ij[:, 1]], n


def _blobs_by_size(xy: np.ndarray, min_points: int, cell: float = 0.006) -> list[np.ndarray]:
    lab, n = grid_blobs(xy, cell)
    out = [lab == i for i in range(1, n + 1)]
    out = [m for m in out if m.sum() >= min_points]
    return sorted(out, key=lambda m: -int(m.sum()))


def _v(a) -> dict[str, float]:
    return {"x": float(a[0]), "y": float(a[1]), "z": float(a[2])}


def perceive(frame: dict[str, Any], want: tuple[str, ...] = ("serving", "stove", "switch", "pot", "bread")) -> dict[str, Any]:
    """Return {item: description or None}; ``missing`` holds why an item was not seen."""
    missing: dict[str, str] = {}
    out = _perceive(frame, want, missing)
    for item in want:
        out.setdefault(item, None)
    out["missing"] = missing
    return out


def _perceive(frame: dict[str, Any], want: tuple[str, ...], missing: dict[str, str]) -> dict[str, Any]:
    world = back_project(frame)
    rgb = np.asarray(frame["rgb"]).astype(np.int32)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx, mn = rgb.max(axis=-1), rgb.min(axis=-1)
    valid = np.isfinite(world).all(axis=-1)
    region = valid & (world[..., 0] > 0.15) & (world[..., 0] < 1.0) & (np.abs(world[..., 1]) < 0.45) & (world[..., 2] < 0.4)

    white = region & (mn > 200) & (np.abs(world[..., 2] + 0.012) < 0.03)
    if white.sum() < 500:
        raise RuntimeError(f"table not seen: {int(white.sum())} white pixels near the expected height")
    table_z = float(np.median(world[..., 2][white]))
    h = world[..., 2] - table_z
    out: dict[str, Any] = {"table_z": table_z}

    pot_px = region & (g - r >= 4) & (b - r >= 2) & (mx > 90) & (mx - mn < 40) & (h > -0.005) & (h < 0.11)
    pot_info = None
    if pot_px.sum() > 200:
        blobs = _blobs_by_size(world[pot_px][:, :2], 200)
        if blobs:
            pts = world[pot_px][blobs[0]]
            try:
                pot_info = _pot(pts, table_z)
            except RuntimeError as exc:
                missing["pot"] = str(exc)
    if "pot" in want:
        if pot_info is None:
            missing.setdefault("pot", f"pot not seen: {int(pot_px.sum())} pot-coloured pixels")
        else:
            out["pot"] = pot_info

    if "serving" in want:
        red = region & (r > 120) & (g < 70) & (b < 70) & (h < 0.02)
        blobs = _blobs_by_size(world[red][:, :2], 300) if red.sum() >= 300 else []
        if not blobs:
            missing["serving"] = f"serving region not seen: {int(red.sum())} red pixels"
        else:
            p = world[red][blobs[0]]
            lo, hi = np.percentile(p[:, :2], 1, axis=0), np.percentile(p[:, :2], 99, axis=0)
            c = 0.5 * (lo + hi)
            out["serving"] = {"center": _v([c[0], c[1], table_z]), "size_xy": [float(hi[0] - lo[0]), float(hi[1] - lo[1])],
                              "n": int(len(p))}

    gray = region & (mx - mn < 8) & (mx < 175) & (mx > 20)
    if pot_info is not None:
        # grey pixels of the pot's own walls are not fixtures
        d = world[..., :2] - np.array([pot_info["center"]["x"], pot_info["center"]["y"]])
        gray &= np.linalg.norm(d, axis=-1) > 0.095

    switch_xy = None
    if "switch" in want or "stove" in want:
        # the switch stands on the arm's +y side of the table (reset range y 0.05-0.21 m); the
        # pot, which a far camera sees grey, starts on the -y side
        tall = gray & (h > 0.035) & (h < 0.125) & (world[..., 1] > 0.02)
        blobs = _blobs_by_size(world[tall][:, :2], 60, cell=0.008)
        if blobs:
            p = world[tall][blobs[0]]
            c = np.median(p, axis=0)
            top = float(np.percentile(p[:, 2], 98))
            switch_xy = c[:2]
            # The hinge stands over the centre of the round base the paddle rises from. The
            # base can merge with the stove plate when the two touch, so the off-state crown
            # (the pad's top, ~21 mm toward -y of the hinge and 7 mm toward the camera, as
            # measured where the base is clear) locates it whenever the crown is fully seen.
            crown = p[p[:, 2] > top - 0.012]
            crown_xy = np.median(crown[:, :2], axis=0)
            base = world[gray & (h > 0.008) & (h < 0.022)]
            base = base[np.linalg.norm(base[:, :2] - switch_xy, axis=1) < 0.06]
            base_xy = None
            if len(base) >= 30:
                base_xy = 0.5 * (np.percentile(base[:, :2], 2, axis=0) + np.percentile(base[:, :2], 98, axis=0))
            crown_seen = (top - table_z) > 0.100 and len(crown) >= 40
            if crown_seen:
                # the seen crown leans toward the camera: farther, lower cameras see more of its front
                lean = 0.012 if frame.get("name") == "frontview" else 0.007
                hinge_xy, hinge_src = crown_xy + np.array([-lean, 0.021]), "crown"
            elif base_xy is not None:
                hinge_xy, hinge_src = base_xy, "base"
            else:
                hinge_xy, hinge_src = np.array([c[0] - 0.019, c[1] + 0.016]), "paddle"
            crown_dy = float(crown_xy[1] - hinge_xy[1])
            out["switch"] = {"center": _v(c), "top_z": top, "n": int(len(p)), "n_base": int(len(base)),
                             "hinge": _v([hinge_xy[0], hinge_xy[1], table_z]), "hinge_source": hinge_src,
                             "base_xy": None if base_xy is None else [float(base_xy[0]), float(base_xy[1])],
                             "crown_dy": crown_dy, "crown": _v([crown_xy[0], crown_xy[1], top]),
                             "state": "on" if crown_dy > -0.005 else "off",
                             "y_span": [float(np.percentile(p[:, 1], 2)), float(np.percentile(p[:, 1], 98))],
                             "x_span": [float(np.percentile(p[:, 0], 2)), float(np.percentile(p[:, 0], 98))]}
        elif "switch" in want:
            missing["switch"] = "switch not seen: no tall grey blob"
        if "switch" not in want:
            out.pop("switch", None)

    if "stove" in want:
        low = gray & (h > 0.006) & (h < 0.03)
        p = world[low]
        if switch_xy is not None:
            # the switch's round base sits beside the stove at the same height
            p = p[np.linalg.norm(p[:, :2] - switch_xy, axis=1) > 0.055]
        blobs = _blobs_by_size(p[:, :2], 1500)
        if not blobs:
            missing["stove"] = f"stove not seen: {len(p)} low grey points, no large plate"
        else:
            q = p[blobs[0]]
            lo, hi = np.percentile(q[:, :2], 0.5, axis=0), np.percentile(q[:, :2], 99.5, axis=0)
            c = 0.5 * (lo + hi)
            out["stove"] = {"center": _v([c[0], c[1], float(np.percentile(q[:, 2], 90))]),
                            "size_xy": [float(hi[0] - lo[0]), float(hi[1] - lo[1])], "n": int(len(q))}

    if "bread" in want:
        orange = region & (r > 110) & (r - b > 70) & (r - g > 35) & (g > 50) & (h > 0.004) & (h < 0.09)
        blobs = _blobs_by_size(world[orange][:, :2], 40, cell=0.005) if orange.sum() >= 40 else []
        if not blobs:
            missing["bread"] = f"bread not seen: {int(orange.sum())} orange pixels"
        else:
            out["bread"] = _bread(world[orange][blobs[0]])
    return out


def _bread(p: np.ndarray) -> dict[str, Any]:
    """Centre, top height and long-axis heading of the bread from its top face."""
    top_z = float(np.percentile(p[:, 2], 95))
    top = p[p[:, 2] > top_z - 0.006]
    c = top.mean(axis=0)
    xy = top[:, :2] - c[:2]
    evals, evecs = np.linalg.eigh(np.cov(xy.T)) if len(top) > 5 else (np.ones(2), np.eye(2))
    major = evecs[:, 1]
    yaw = float(np.arctan2(major[1], major[0]))
    along = xy @ major
    across = xy @ np.array([-major[1], major[0]])
    return {"center": _v([c[0], c[1], top_z]), "top_z": top_z, "yaw": yaw,
            "length": float(np.percentile(along, 98) - np.percentile(along, 2)),
            "width": float(np.percentile(across, 98) - np.percentile(across, 2)),
            "n": int(len(p))}


def _pot(pts: np.ndarray, table_z: float) -> dict[str, Any]:
    floor_z = float(np.percentile(pts[:, 2], 1))
    floor_z = max(table_z, min(floor_z, table_z + 0.03))
    top_z = float(np.percentile(pts[:, 2], 99.5))
    # handles are the only pot material above the rim; the rim sits ~20 mm under their tops
    rim_z = top_z - 0.02
    handles = pts[pts[:, 2] > rim_z + 0.006]
    yaw_y = None
    hc = []
    if len(handles) >= 20:
        xy = handles[:, :2] - handles[:, :2].mean(axis=0)
        _, evecs = np.linalg.eigh(np.cov(xy.T))
        axis = evecs[:, 1]  # the two handles lie apart along the pot's local y
        s = xy @ axis
        a, b_ = handles[s < 0], handles[s >= 0]
        if len(a) >= 8 and len(b_) >= 8:
            hc = [np.median(a, axis=0), np.median(b_, axis=0)]
            d = hc[1][:2] - hc[0][:2]
            yaw_y = float(np.arctan2(d[1], d[0]))
    if yaw_y is None:
        raise RuntimeError(f"pot handles not resolved: {len(handles)} points above the rim")
    ey = np.array([np.cos(yaw_y), np.sin(yaw_y)])
    ex = np.array([ey[1], -ey[0]])
    body = pts[pts[:, 2] > floor_z + 0.01][:, :2]
    u, v = body @ ex, body @ ey
    cu = 0.5 * (np.percentile(u, 1) + np.percentile(u, 99))
    cv = 0.5 * (np.percentile(v, 1) + np.percentile(v, 99))
    c_box = cu * ex + cv * ey
    c_handles = 0.5 * (hc[0][:2] + hc[1][:2])
    center = 0.5 * (c_box + c_handles)
    handles_out = []
    for sgn in (-1.0, 1.0):
        p = center + sgn * POT_HANDLE_OFFSET_M * ey
        handles_out.append({"x": float(p[0]), "y": float(p[1]), "z": top_z})
    sep = float(np.linalg.norm(hc[1][:2] - hc[0][:2]))
    size_u = float(np.percentile(u, 99) - np.percentile(u, 1))
    size_v = float(np.percentile(v, 99) - np.percentile(v, 1))
    # the pot is 114 x 134 mm with handles 120 mm apart: anything else is a partial view
    if not (0.105 < sep < 0.135 and abs(size_u - 0.113) < 0.02 and abs(size_v - 0.133) < 0.02):
        raise RuntimeError(f"pot partly hidden: handles {sep * 1000:.0f} mm apart, footprint "
                           f"{size_u * 1000:.0f} x {size_v * 1000:.0f} mm")
    return {"center": _v([center[0], center[1], floor_z]), "yaw_y": yaw_y, "top_z": top_z, "floor_z": floor_z,
            "handles": handles_out, "handle_sep": float(np.linalg.norm(hc[1][:2] - hc[0][:2])),
            "size_uv": [float(np.percentile(u, 99) - np.percentile(u, 1)), float(np.percentile(v, 99) - np.percentile(v, 1))],
            "c_box": [float(c_box[0]), float(c_box[1])], "c_handles": [float(c_handles[0]), float(c_handles[1])]}



# ---------------------------------------------------------------------------
# Node: localize the requested kitchen items in one camera's RGB-D frame.
# ---------------------------------------------------------------------------
import logging
from typing import TypedDict

from gap import NodeContext

_log = logging.getLogger(__name__)


class Output(TypedDict):
    scene: dict
    table_z: float
    found: bool


def run(ctx: NodeContext, observation: dict, want: list, required: list | None = None,
        camera_name: str = "agentview") -> Output:
    cams = observation.get("cameras") or []
    if isinstance(cams, dict):
        cams = list(cams.values())
    frame = next((c for c in cams if c.get("name") == camera_name), None)
    if frame is None:
        raise RuntimeError(f"no camera frame named {camera_name!r}")
    scene = perceive(frame, tuple(want))
    req = list(want if required is None else required)
    lost = {k: scene["missing"].get(k, "not seen") for k in req if scene.get(k) is None}
    summary = {k: (v.get("center") if isinstance(v, dict) and "center" in v else v)
               for k, v in scene.items() if k != "missing"}
    _log.info("scene", extra={"data": {"camera": camera_name, "items": summary, "missing": scene["missing"]}})
    if lost:
        raise RuntimeError(f"{camera_name}: " + "; ".join(lost.values()))
    return {"scene": scene, "table_z": float(scene["table_z"]), "found": all(scene.get(k) is not None for k in want)}
