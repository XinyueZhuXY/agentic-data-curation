"""Relative plate-vs-pegs measurement from one wrist frame taken above the slot: the held plate is
seen edge-on, the pegs of both rails beside it.  Both are measured in the same image, so the
camera's own pose error largely cancels."""
import numpy as np
from scipy import ndimage

import plib


def measure(obs: dict, cam_name: str, slot_xy, d2, rail_top_z: float, side_bias_m: float = 0.004):
    cam = plib.camera(obs, cam_name)
    P, rgb, ok, rng = plib.cloud(cam)
    slot_xy = np.asarray(slot_xy, float)[:2]
    d = np.asarray(d2, float)[:2]
    d = d / np.linalg.norm(d)
    perp = np.array([-d[1], d[0]])
    h = P[..., 2] - (rail_top_z - 0.015)              # height above the mat under the rack
    rel = P[..., :2] - slot_xy
    s = rel @ d
    t = rel @ perp
    near = ok & (np.abs(s) < 0.10) & (np.abs(t) < 0.12)
    sat = plib.saturation(rgb)
    # the plate: coloured, edge-on, above the pegs, close to the slot line
    pm = near & (h > 0.095) & (h < 0.30) & (sat > 0.2) & (np.abs(s) < 0.04)
    if pm.sum() < 80:
        raise RuntimeError(f"slot view: plate not seen ({int(pm.sum())} px)")
    hp = h[pm]
    hb = float(np.percentile(hp, 2))
    low = pm & (h < hb + 0.05)
    sp = float(np.median(s[low]))
    # pegs beside it
    pg = near & (h > 0.035) & (h < 0.098) & (np.abs(s - sp) > 0.008) & (np.abs(t) > 0.03) & (np.abs(t) < 0.08)
    pts = P[pg]
    if len(pts) < 30:
        raise RuntimeError("slot view: pegs not seen")
    cam_xy = plib.cam_matrix(cam)[:2, 3]
    cell = 0.003
    xy = pts[:, :2]
    lo = xy.min(0)
    ij = np.floor((xy - lo) / cell).astype(int)
    occ = np.zeros(ij.max(0) + 1, dtype=bool)
    occ[ij[:, 0], ij[:, 1]] = True
    lab, nl = ndimage.label(ndimage.binary_closing(occ, iterations=1))
    pl = lab[ij[:, 0], ij[:, 1]]
    pegs = []
    for k in range(1, nl + 1):
        sel = pl == k
        if sel.sum() < 10:
            continue
        q = pts[sel]
        top = q[q[:, 2] > np.percentile(q[:, 2], 60)]
        m2 = np.median(top[:, :2], 0)
        ray = m2 - cam_xy
        m2 = m2 + side_bias_m * ray / max(np.linalg.norm(ray), 1e-6)
        r2 = m2 - slot_xy
        pegs.append((float(r2 @ d), float(r2 @ perp), int(sel.sum())))
    gaps = []
    for sign in (-1, 1):
        row = [(ps, pt) for ps, pt, _ in pegs if sign * pt > 0.03]
        left = [ps for ps, _ in row if ps < sp]
        right = [ps for ps, _ in row if ps > sp]
        if left and right:
            a, b = max(left), min(right)
            if 0.025 < b - a < 0.06:
                gaps.append(0.5 * (a + b))
    if not gaps:
        raise RuntimeError(f"slot view: no peg pair around the plate ({len(pegs)} pegs)")
    g = float(np.mean(gaps))
    return {"plate_s": sp, "gap_s": g, "offset": g - sp, "n_gaps": len(gaps), "pegs": pegs, "plate_bottom_h": hb}
