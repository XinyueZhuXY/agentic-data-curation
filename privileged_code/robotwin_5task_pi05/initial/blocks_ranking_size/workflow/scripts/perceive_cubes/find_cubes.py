"""Find the three cubes by height above the table in a fixed camera's depth and rank them by size.

Adapted from perceiving-objects-by-height: every valid depth pixel is lifted to
the world frame, pixels standing 12-90 mm above the table top are grouped into
8-connected blobs, and each blob's top face (the points within 6 mm of its
95th-percentile height) gives the cube's side (top height above the table), its
centre (the centre of the minimum-area rectangle around the top face) and its
yaw (that rectangle's heading, folded into [-45, 45) degrees). The colour is
never used: the task says the colour does not tell the cubes apart, size does.
"""

import logging
import math
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.ndimage import binary_opening, label
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)

TABLE_Z = 0.74
RANKS = ("large", "medium", "small")


class Output(TypedDict):
    route: str
    cubes: list
    blobs: list
    n_blobs: int
    evidence: str


def _pose_matrix(pose: dict[str, Any]) -> np.ndarray:
    rot, pos = pose["rotation"], pose["position"]
    m = np.eye(4)
    m[:3, :3] = Rotation.from_quat([rot["x"], rot["y"], rot["z"], rot["w"]]).as_matrix()
    m[:3, 3] = [pos["x"], pos["y"], pos["z"]]
    return m


def _frame(obs: dict[str, Any], name: str) -> dict[str, Any]:
    cams = obs["cameras"]
    if isinstance(cams, dict):
        cams = list(cams.values())
    return next(c for c in cams if c["name"] == name)


def _world_points(frame: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    depth = np.asarray(frame["depth"], dtype=np.float64)
    k = np.asarray(frame["intrinsics"], dtype=np.float64)
    h, w = depth.shape
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    cam = np.stack([(us - k[0, 2]) * depth / k[0, 0], (vs - k[1, 2]) * depth / k[1, 1], depth], -1)
    m = _pose_matrix(frame["pose"])
    return cam @ m[:3, :3].T + m[:3, 3], depth > 0


def _min_area_rect(xy: np.ndarray) -> tuple[float, list[float], list[float]]:
    """Heading (deg in [-45, 45)), centre and side lengths of the smallest rectangle around xy."""
    best = None
    for deg in np.arange(-45.0, 45.0, 0.5):
        a = math.radians(deg)
        u = np.array([math.cos(a), math.sin(a)])
        v = np.array([-math.sin(a), math.cos(a)])
        pu, pv = xy @ u, xy @ v
        lu, hu, lv, hv = pu.min(), pu.max(), pv.min(), pv.max()
        area = (hu - lu) * (hv - lv)
        if best is None or area < best[0]:
            c = u * (lu + hu) / 2 + v * (lv + hv) / 2
            best = (area, float(deg), c.tolist(), [float(hu - lu), float(hv - lv)])
    return best[1], best[2], best[3]


def _occluded_edge(depth: np.ndarray, vs: np.ndarray, us: np.ndarray, reach: int = 2) -> np.ndarray:
    """Pixels next to the image border or to something at least 2 cm nearer the camera.

    Along such an edge the top face is cut off by the view (the frame, a finger, a nearer
    cube), not by the cube's own edge.
    """
    h, w = depth.shape
    out = (vs < reach) | (us < reach) | (vs >= h - reach) | (us >= w - reach)
    d0 = depth[vs, us]
    for dv in (-reach, 0, reach):
        for du in (-reach, 0, reach):
            if dv == 0 and du == 0:
                continue
            v2 = np.clip(vs + dv, 0, h - 1)
            u2 = np.clip(us + du, 0, w - 1)
            d2 = depth[v2, u2]
            out |= (d2 > 0) & (d2 < d0 - 0.02)
    return out


def _measure(p: np.ndarray, vs: np.ndarray | None = None, us: np.ndarray | None = None,
             depth: np.ndarray | None = None) -> dict[str, Any] | None:
    """One cube from the points of its blob: top face = points within 6 mm of the 95th-percentile height.

    The side comes from the top's height above the table, so it is right even when the top
    face is only partly seen. When the visible top is shorter than the side along one of its
    rectangle's axes and the cut-off edge is an occlusion edge (image border, a nearer
    object), the centre is moved away from that edge by the missing length: the cube is
    known to be a square of that side.
    """
    z95 = np.percentile(p[:, 2], 95)
    sel = p[:, 2] > z95 - 0.006
    top = p[sel]
    if len(top) < 10:
        return None
    side = float(np.median(top[:, 2]) - TABLE_Z)
    yaw, c, ext = _min_area_rect(top[:, :2])
    c = np.array(c, dtype=np.float64)
    clipped = False
    if depth is not None and vs is not None:
        occ = _occluded_edge(depth, vs[sel], us[sel])
        a = math.radians(yaw)
        axes = (np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)]))
        for axis, e in zip(axes, ext):
            missing = side - e
            if missing < 0.003 or occ.sum() < 3:
                continue
            proj = (top[occ, :2] - c) @ axis
            # the cut is on the side where the occlusion-edge pixels lie (well off the middle)
            m = float(np.mean(proj))
            if abs(m) > e / 4:
                c = c + np.sign(m) * axis * min(missing, side) / 2
                clipped = True
    return {"side": side, "center": {"x": float(c[0]), "y": float(c[1]), "z": TABLE_Z + side / 2},
            "yaw_deg": yaw, "top_extent": ext, "n_top": int(len(top)), "clipped": clipped}


def _inside(xy: np.ndarray, cube: dict[str, Any], margin: float) -> np.ndarray:
    """Points whose xy falls inside the cube's footprint (side x side at its yaw) grown by `margin`."""
    a = math.radians(cube["yaw_deg"])
    u = np.array([math.cos(a), math.sin(a)])
    v = np.array([-math.sin(a), math.cos(a)])
    d = xy - np.array([cube["center"]["x"], cube["center"]["y"]])
    h = cube["side"] / 2 + margin
    return (np.abs(d @ u) <= h) & (np.abs(d @ v) <= h)


def detect(frame: dict[str, Any], min_h: float = 0.012, max_h: float = 0.09,
           min_px: int = 25) -> list[dict[str, Any]]:
    """Cubes standing on the table in one depth frame.

    Cubes that touch in the image (one partly behind another) form one blob, so
    each blob is peeled: the tallest top face is measured, every point inside
    that cube's footprint (its top and visible sides) is removed, and what is
    left is split into blobs again and measured the same way.
    """
    pts, valid = _world_points(frame)
    depth = np.asarray(frame["depth"], dtype=np.float64)
    vv, uu = np.indices(depth.shape)
    hgt = pts[..., 2] - TABLE_Z
    mask = (valid & (hgt > min_h) & (hgt < max_h) & (np.abs(pts[..., 0]) < 0.45)
            & (pts[..., 1] > -0.40) & (pts[..., 1] < 0.25))
    mask = binary_opening(mask, structure=np.ones((2, 2)))
    cubes: list[dict[str, Any]] = []
    todo = [mask]
    while todo:
        m = todo.pop()
        lab, n = label(m, structure=np.ones((3, 3)))
        for i in range(1, n + 1):
            sel = lab == i
            if sel.sum() < min_px:
                continue
            cube = _measure(pts[sel], vv[sel], uu[sel], depth)
            if cube is None:
                continue
            cube["n_px"] = int(sel.sum())
            cubes.append(cube)
            rest = sel.copy()
            rest[sel] = ~_inside(pts[sel][:, :2], cube, 0.006)
            if rest.sum() >= min_px:
                todo.append(binary_opening(rest, structure=np.ones((2, 2))))
    return cubes


def run(ctx: NodeContext, camera_name: str = "head_camera", min_side_m: float = 0.03,
        max_side_m: float = 0.075) -> Output:
    obs = ctx.tool("robot.get_observation")
    blobs = detect(_frame(obs, camera_name))
    cubes = [b for b in blobs if min_side_m <= b["side"] <= max_side_m]
    if len(cubes) > 3:  # a stray fragment: keep the three best-seen top faces
        cubes = sorted(cubes, key=lambda b: -b["n_top"])[:3]
    cubes.sort(key=lambda b: -b["side"])
    for name, b in zip(RANKS, cubes):
        b["rank"] = name
    ev = ", ".join(f"{b.get('rank', '?')}: side {b['side'] * 1000:.1f} mm at "
                   f"({b['center']['x']:.3f}, {b['center']['y']:.3f}) yaw {b['yaw_deg']:.1f}" for b in cubes)
    log.info("cubes", extra={"data": {"cubes": cubes, "n_blobs": len(blobs)}})
    route = "found" if len(cubes) == 3 else "not_found"
    return {"route": route, "cubes": cubes[:3], "blobs": blobs, "n_blobs": len(blobs), "evidence": ev}
