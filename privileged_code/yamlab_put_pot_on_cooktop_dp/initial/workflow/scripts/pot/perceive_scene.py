"""Perceive the pot (circle fit of its wall in top-camera depth, handle axis from the copper handle pixels in all
cameras) and the cooktop (top face in top-camera depth). Vision only."""
import logging
import os
import sys
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import potlib as pl  # noqa: E402

log = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    pot_center: list
    pot_radius: float
    handle_axis_deg: float
    handle_z: float
    rim_z: float
    cooktop_center: list
    cooktop_top_z: float
    n_copper: int
    evidence: str


def run(ctx: NodeContext, settle_frames: int = 6) -> Output:
    if settle_frames > 0:
        ctx.tool("robot.wait_steps", frames=int(settle_frames))   # the first rendered frame is stale
    obs = ctx.tool("robot.get_observation")
    cs = pl.cams(obs)
    top = cs["top"]
    W, valid = pl.world_points(top)
    rgb = np.asarray(top["rgb"], float)
    H = W[..., 2] - pl.TABLE_Z
    pot = (valid & (rgb[..., 2] > rgb[..., 0] + 2) & (rgb.sum(-1) > 45) & (rgb.sum(-1) < 300)
           & (H > 0.02) & (H < 0.22) & (W[..., 1] > -0.12) & (W[..., 0] > 0.45) & (W[..., 0] < 1.0))
    xy = W[pot][:, :2]
    if len(xy) < 200:
        raise RuntimeError(f"pot not found in top camera: only {len(xy)} pot-coloured pixels")
    c, r = pl.fit_circle(xy)
    for _ in range(4):
        res = np.abs(np.linalg.norm(xy - c, axis=1) - r)
        keep = res < max(0.008, 2.5 * np.median(res))
        c, r = pl.fit_circle(xy[keep])
    if not (0.11 < r < 0.145):
        raise RuntimeError(f"pot circle fit radius {r:.3f} m out of range (center {c.round(3).tolist()})")
    rim_z = float(np.percentile(W[pot][:, 2], 99))

    # copper handle pixels from every camera, near the pot rim radius band
    ang, hz, per, pts = [], [], {}, []
    for name, cam in cs.items():
        P, v = pl.world_points(cam)
        im = np.asarray(cam["rgb"], float)
        rr, gg, bb = im[..., 0], im[..., 1], im[..., 2]
        h = P[..., 2] - pl.TABLE_Z
        rad = np.linalg.norm(P[..., :2] - c, axis=-1)
        cop = v & (rr > gg + 25) & (gg > bb) & (rr > 80) & (h > 0.12) & (h < 0.25) & (rad > r + 0.003) & (rad < r + 0.07)
        p = P[cop]
        if len(p):
            ang.append(np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0]))
            hz.append(p[:, 2])
            per[name] = ang[-1]
            pts.append(p)
    n_cop = int(sum(len(a) for a in ang))
    if n_cop < 8:
        raise RuntimeError(f"handles not seen: {n_cop} copper pixels")
    a = np.concatenate(ang)
    axis = 0.5 * np.arctan2(np.mean(np.sin(2 * a)), np.mean(np.cos(2 * a)))
    # orient the axis toward +y (the left arm's handle)
    if np.sin(axis) < 0:
        axis += np.pi
    handle_z = float(np.median(np.concatenate(hz)))
    axis_mean = float(axis)
    axis, fit_score = pl.fit_handle_axis(np.concatenate(pts), c, r, rim_z, axis_mean)
    if np.sin(axis) < 0:
        axis += np.pi
    alt = {}
    for nm, aa in per.items():
        ax2 = 0.5 * np.arctan2(np.mean(np.sin(2 * aa)), np.mean(np.cos(2 * aa)))
        alt[nm] = round(float(np.degrees(ax2 if np.sin(ax2) >= 0 else ax2 + np.pi)), 1)
        # per-handle circular means
        for side, sel in (("p", np.cos(aa - ax2) > 0), ("n", np.cos(aa - ax2) <= 0)):
            if sel.sum() >= 3:
                m = np.degrees(np.arctan2(np.mean(np.sin(aa[sel])), np.mean(np.cos(aa[sel]))))
                alt[f"{nm}_{side}"] = [round(float(m), 1), int(sel.sum())]
    alt["mean_deg"] = round(float(np.degrees(axis_mean)), 1)
    alt["fit_deg"] = round(float(np.degrees(axis)), 1)
    alt["fit_score_m"] = round(float(fit_score), 4)
    log.info("axis_alternatives", extra={"data": alt})

    # cooktop: the flat top face ~6 cm above the table on the right half
    ck = valid & (H > 0.035) & (H < 0.09) & (W[..., 1] < -0.08) & (W[..., 1] > -0.6) & (W[..., 0] > 0.45) & (W[..., 0] < 1.0)
    if ck.sum() < 200:
        raise RuntimeError(f"cooktop not found: {int(ck.sum())} pixels")
    ck_pts = W[ck]
    ck_top = float(np.median(ck_pts[:, 2]))
    face = ck_pts[np.abs(ck_pts[:, 2] - ck_top) < 0.01]
    lo, hi = np.percentile(face[:, :2], 2, axis=0), np.percentile(face[:, :2], 98, axis=0)
    ck_c = (lo + hi) / 2
    ev = (f"pot c=({c[0]:.3f},{c[1]:.3f}) r={r:.3f} rim_z={rim_z:.3f}; handle axis {np.degrees(axis):.1f} deg from {n_cop} px, "
          f"handle z {handle_z:.3f}; cooktop c=({ck_c[0]:.3f},{ck_c[1]:.3f}) top z {ck_top:.3f}")
    log.info("scene", extra={"data": {"evidence": ev}})
    return {"route": "found", "pot_center": [float(c[0]), float(c[1])], "pot_radius": float(r),
            "handle_axis_deg": float(np.degrees(axis)), "handle_z": handle_z, "rim_z": rim_z,
            "cooktop_center": [float(ck_c[0]), float(ck_c[1])], "cooktop_top_z": ck_top,
            "n_copper": n_cop, "evidence": ev}
