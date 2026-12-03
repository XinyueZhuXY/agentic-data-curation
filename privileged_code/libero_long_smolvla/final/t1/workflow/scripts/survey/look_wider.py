"""Second look for a box the scene camera cannot see.

A carton falling at the start can knock a box off towards the front edge of
the table, below the bottom of the scene camera's image. When the scene
camera finds no box left this node raises the hand to a survey pose over
the front of the table, looks straight down with the wrist camera, and runs
the same top-height box finder on that view; when the scene camera already
found one it passes that choice straight through and does not move.
"""

import logging
import math
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

logger = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    target_obb: dict[str, Any] | None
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
    route: str,
    target_obb: dict[str, Any] | None,
    surface_z: float,
    basket_obb: dict[str, Any],
    look_xyz: Any = (0.62, -0.05, 0.45),
    centre: Any = (0.68, -0.05),
    half_m: float = 0.33,
    strip_clear_m: float = 0.025,
) -> Output:
    if route == "found":
        return {"route": "found", "target_obb": target_obb, "evidence": "scene camera found a box"}
    here = ctx.tool("robot.get_ee_pose")["pose"]
    try:
        ctx.tool("robot.go_to_pose_cartesian",
                 pose={"position": {"x": float(look_xyz[0]), "y": float(look_xyz[1]), "z": float(look_xyz[2])},
                       "rotation": here["rotation"]})
    except Exception as exc:  # noqa: BLE001
        logger.info("[look] survey pose not reached: %s", str(exc)[:200])
    obs = ctx.tool("robot.get_observation")
    cams = obs.get("cameras") or []
    if isinstance(cams, dict):
        cams = list(cams.values())
    cam = next((c for c in cams if "eye_in_hand" in (c.get("name") or "")), None)
    if cam is None:
        return {"route": "not_found", "target_obb": None, "evidence": "no wrist camera"}
    pts = _cam_points(cam)
    bc, be = basket_obb["center"], basket_obb["extent"]

    def outside(c):
        return not (abs(c["x"] - float(bc["x"])) <= float(be["x"]) + 0.01
                    and abs(c["y"] - float(bc["y"])) <= float(be["y"]) + 0.01)

    table_z, comps = flat_boxes(pts, float(surface_z), centre, half_m, step_m=0.004)
    # a box top stands >= 2.5 cm over the plane here; the table's front-edge
    # strip reads ~2 cm and must not pass for a box
    keep = [c for c in comps if 0.05 <= c["length"] <= 0.11 and 0.033 <= c["width"] <= 0.065
            and c["top"] >= strip_clear_m and outside(c)]
    if not keep:
        # The table's front edge reads as a raised strip about a centimetre
        # high, and a box thrown onto it merges with it. Box tops stand higher
        # than that strip: look again keeping only cells above it.
        _, comps2 = flat_boxes(pts, float(surface_z), centre, half_m, step_m=0.004, min_h=strip_clear_m)
        keep = [c for c in comps2 if 0.05 <= c["length"] <= 0.11 and 0.033 <= c["width"] <= 0.065 and outside(c)]
        comps = comps + comps2
    rows = [{k: round(v, 3) if isinstance(v, float) else v for k, v in c.items()} for c in comps]
    if not keep:
        ev = f"wrist look found no box either: {rows[:8]}"
        logger.info("[look] " + ev)
        return {"route": "not_found", "target_obb": None, "evidence": ev}
    c = max(keep, key=lambda c: c["top"])
    yaw = math.radians(c["yaw_deg"])
    obb = {"center": {"x": c["x"], "y": c["y"], "z": table_z + 0.5 * c["top"]},
           "extent": {"x": 0.5 * c["length"], "y": 0.5 * c["width"], "z": 0.5 * c["top"]},
           "orientation": {"w": math.cos(yaw / 2), "x": 0.0, "y": 0.0, "z": math.sin(yaw / 2)}}
    ev = f"wrist look found {len(keep)} box(es); chose {rows[comps.index(c)]}"
    logger.info("[look] " + ev)
    return {"route": "found", "target_obb": obb, "evidence": ev}
