"""Re-measure the box from the wrist camera at hover, then line up over it.

At hover the hand camera looks straight down from ~25 cm: it sees the box's
whole top, which the scene camera sees obliquely (and partly hidden when a
carton stands in front of it). The same top-height grid the survey uses is
run on the wrist depth around the expected centre; the box-sized component
nearest that centre corrects the grasp XY by its centre error (keeping any
deliberate slide of the grasp along the box), the closing heading (kept on the same
branch, only turned by the small measured yaw difference) and the top height.
If nothing box-like is seen the survey's grasp is kept. When the correction
moves the grasp, the hand re-centres at hover before the descend.
"""

import logging
import math
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

logger = logging.getLogger(__name__)


class Output(TypedDict):
    grasp_pose: dict[str, Any]
    shift_m: float
    refined: bool
    evidence: str


# ---- shared: flat boxes from a top-height grid (pasted into the scripts that use it)
def _cam_points(frame):
    depth = np.asarray(frame["depth"], dtype=np.float64)
    k = np.asarray(frame["intrinsics"], dtype=np.float64)
    h, w = depth.shape
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    valid = np.isfinite(depth) & (depth > 0)
    z = depth[valid]
    pc = np.stack([(us[valid] - k[0, 2]) * z / k[0, 0], (vs[valid] - k[1, 2]) * z / k[1, 1], z], axis=-1)
    rot, pos = frame["pose"]["rotation"], frame["pose"]["position"]
    r = Rotation.from_quat([rot["x"], rot["y"], rot["z"], rot["w"]]).as_matrix()
    return pc @ r.T + np.array([pos["x"], pos["y"], pos["z"]])


def flat_boxes(pts, surface_z, centre, half, cell=0.005, cut_m=0.12, tall_m=0.06, step_m=0.008,
               min_h=0.008, max_h=0.06, split_cells=230):
    """Flat boxes on a table from world points, by the TOP height seen in each grid cell.

    Points are binned on a horizontal grid around ``centre`` (+-``half``); each
    cell keeps its highest point below ``cut_m`` above the surface (the hand
    and the tops of cartons are above the cut and simply vanish). The table
    level is re-measured locally as the median top of cells near the fitted
    surface, so a plane that is off by a centimetre does not matter. Cells
    standing ``min_h``-``max_h`` above that level are box tops; a cell taller
    than ``tall_m`` is a carton or can side and is dropped, so a box touching a
    carton is cut free of it. Neighbouring box cells join only when their tops
    differ by less than ``step_m``, so a box lying on another box is its own
    component. A blob of more than ``split_cells`` cells (two boxes pushed
    together by a falling carton) is split in two. Returns (table_z,
    [component dicts]).
    """
    c = np.asarray(centre, dtype=float)
    n = int(round(2 * half / cell))
    rel = pts[:, :2] - (c - half)
    ij = np.floor(rel / cell).astype(int)
    hgt = pts[:, 2] - surface_z
    keep = (ij[:, 0] >= 0) & (ij[:, 0] < n) & (ij[:, 1] >= 0) & (ij[:, 1] < n) & (hgt < cut_m) & (hgt > -0.05)
    ij, hgt = ij[keep], hgt[keep]
    tf = np.full(n * n, -np.inf)
    np.maximum.at(tf, ij[:, 0] * n + ij[:, 1], hgt)
    top = np.where(np.isfinite(tf), tf, np.nan).reshape(n, n)
    near = top[np.isfinite(top) & (np.abs(top) < 0.015)]
    t0 = float(np.median(near)) if near.size > 20 else 0.0
    h = top - t0
    box = np.isfinite(h) & (h >= min_h) & (h <= max_h)
    tall = np.isfinite(h) & (h > tall_m)
    # grow the tall mask by one cell: a carton's base ring reads as low cells
    from scipy.ndimage import binary_dilation as _dil
    box &= ~_dil(tall, iterations=1)
    # flood fill that only steps between neighbours of similar top height
    comps = []
    hq = np.where(box, h, np.nan)
    visited = np.zeros((n, n), dtype=bool)
    for i0 in range(n):
        for j0 in range(n):
            if not box[i0, j0] or visited[i0, j0]:
                continue
            stack = [(i0, j0)]
            visited[i0, j0] = True
            cells = []
            while stack:
                i, j = stack.pop()
                cells.append((i, j))
                for di in (-1, 0, 1):
                    for dj in (-1, 0, 1):
                        a, b = i + di, j + dj
                        if 0 <= a < n and 0 <= b < n and box[a, b] and not visited[a, b] \
                                and abs(hq[a, b] - hq[i, j]) < step_m:
                            visited[a, b] = True
                            stack.append((a, b))
            if len(cells) < 12:
                continue
            idx = np.array(cells)
            parts = [idx]
            if len(cells) > split_cells:
                parts = _split_two(idx)
            for part in parts:
                comps.append(_describe_cells(part, hq, cell, c, half))
    return t0 + surface_z, comps


def _split_two(idx):
    """Two boxes lying against each other read as one blob: 2-means on the cells,
    seeded at the two ends of the blob's long axis."""
    xy = idx.astype(float)
    m = xy.mean(axis=0)
    _, evec = np.linalg.eigh(np.cov((xy - m).T))
    a = (xy - m) @ evec[:, 1]
    cents = np.array([xy[a.argmin()], xy[a.argmax()]])
    lab = np.zeros(len(xy), dtype=int)
    for _ in range(10):
        d = np.linalg.norm(xy[:, None, :] - cents[None], axis=2)
        lab = d.argmin(axis=1)
        if lab.min() == lab.max():
            return [idx]
        cents = np.array([xy[lab == k].mean(axis=0) for k in (0, 1)])
    return [idx[lab == 0], idx[lab == 1]]


def _describe_cells(idx, hq, cell, c, half):
    if True:
        if True:
            xy = (idx + 0.5) * cell + (c - half)
            hs = hq[idx[:, 0], idx[:, 1]]
            m = xy.mean(axis=0)
            cov = np.cov((xy - m).T)
            ev, evec = np.linalg.eigh(cov)
            major = evec[:, 1]
            if major[0] < 0:
                major = -major
            minor = np.array([-major[1], major[0]])
            a_ = (xy - m) @ major
            b_ = (xy - m) @ minor
            alo, ahi = a_.min() - 0.5 * cell, a_.max() + 0.5 * cell
            blo, bhi = b_.min() - 0.5 * cell, b_.max() + 0.5 * cell
            ctr = m + major * 0.5 * (alo + ahi) + minor * 0.5 * (blo + bhi)
            return {"x": float(ctr[0]), "y": float(ctr[1]), "length": float(ahi - alo),
                    "width": float(bhi - blo), "top": float(np.median(hs)),
                    "yaw_deg": float(np.degrees(np.arctan2(major[1], major[0]))), "cells": int(len(idx))}



def run(
    ctx: NodeContext,
    grasp_pose: dict[str, Any],
    align_pose: dict[str, Any],
    target_obb: dict[str, Any],
    hand_to_pad_m: float = 0.107,
    grip_below_top_m: float = 0.0075,
    grip_above_table_m: float = 0.0105,
    search_m: float = 0.035,
    max_yaw_deg: float = 25.0,
    tilted_hover: dict[str, Any] | None = None,
    tilt_hover_m: float = 0.15,
) -> Output:
    obs = ctx.tool("robot.get_observation")
    cams = obs.get("cameras") or []
    if isinstance(cams, dict):
        cams = list(cams.values())
    cam = next((c for c in cams if "eye_in_hand" in (c.get("name") or "")), None)
    g = grasp_pose["position"]
    table_z = float(target_obb["center"]["z"]) - float(target_obb["extent"]["z"])
    out = {"grasp_pose": grasp_pose, "shift_m": 0.0, "refined": False, "evidence": "no wrist camera"}
    if cam is None:
        return out
    pts = _cam_points(cam)
    ox, oy = float(target_obb["center"]["x"]), float(target_obb["center"]["y"])
    t_z, comps = flat_boxes(pts, table_z, (ox, oy), 0.12)
    cands = [c for c in comps if 0.045 <= c["length"] <= 0.11 and 0.025 <= c["width"] <= 0.065
             and math.hypot(c["x"] - ox, c["y"] - oy) < search_m]
    q = target_obb["orientation"]
    yaw0 = math.degrees(2 * math.atan2(float(q["z"]), float(q["w"])))
    if not cands:
        out["evidence"] = f"wrist saw no box within {search_m * 1000:.0f} mm: {[{k: round(v, 3) for k, v in c.items()} for c in comps][:6]}"
        logger.info("[refine] " + out["evidence"])
        return out
    c = min(cands, key=lambda c: math.hypot(c["x"] - ox, c["y"] - oy))
    # the survey's grasp may sit off the box centre on purpose (a slide along
    # the box to clear an obstacle): move it by the measured centre error only
    dx, dy = c["x"] - ox, c["y"] - oy
    dyaw = (c["yaw_deg"] - yaw0 + 90.0) % 180.0 - 90.0
    if abs(dyaw) > max_yaw_deg:
        dyaw = 0.0
    r = grasp_pose["rotation"]
    rot = Rotation.from_euler("z", dyaw, degrees=True) * Rotation.from_quat([r["x"], r["y"], r["z"], r["w"]])
    x, y, z, w = rot.as_quat()
    grip_z = max(t_z + grip_above_table_m, t_z + c["top"] - grip_below_top_m)
    # the grip point moves by the measured error; the hand sits hand_to_pad_m
    # back along the approach (straight up for a level hand, pitched for a far one)
    a = rot.as_matrix()[:, 2]
    old_grip = np.array([float(g["x"]), float(g["y"]), float(g["z"])]) + hand_to_pad_m * a
    grip = np.array([old_grip[0] + dx, old_grip[1] + dy, grip_z])
    hand = grip - hand_to_pad_m * a
    nx, ny = float(hand[0]), float(hand[1])
    new = {"position": {"x": nx, "y": ny, "z": float(hand[2])},
           "rotation": {"w": float(w), "x": float(x), "y": float(y), "z": float(z)}}
    if tilted_hover:
        hv = hand - tilt_hover_m * a
        hover = {"position": {"x": float(hv[0]), "y": float(hv[1]), "z": float(hv[2])}, "rotation": new["rotation"]}
    else:
        hover = {"position": {"x": nx, "y": ny, "z": float(align_pose["position"]["z"])}, "rotation": new["rotation"]}
    shift = math.hypot(dx, dy)
    ev = (f"wrist box ({c['x']:.3f}, {c['y']:.3f}) {c['length'] * 1000:.0f}x{c['width'] * 1000:.0f} mm top "
          f"{c['top'] * 1000:.0f} mm over table {t_z:.3f}; shift {shift * 1000:.0f} mm, yaw {dyaw:+.1f} deg, "
          f"hand z {new['position']['z']:.3f} (was {g['z']:.3f})")
    if shift > 0.004 or abs(dyaw) > 3.0:
        ctx.tool("robot.go_to_pose_cartesian", pose=hover)
    logger.info("[refine] " + ev, extra={"data": {"shift": shift, "dyaw": dyaw}})
    return {"grasp_pose": new, "shift_m": shift, "refined": True, "evidence": ev}
