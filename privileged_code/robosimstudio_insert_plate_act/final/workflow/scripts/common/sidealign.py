"""Plate-vs-gap offset along the rails from the side camera: the held plate's lower rim near the
near rail line and the pegs on that rail either side of it, measured in one frame at about the
same distance from the camera (camera pose errors largely cancel)."""
import numpy as np
from scipy import ndimage

import plib


def measure(obs: dict, cam_name: str, slot_xy, d2, rail_top_z: float, row_half: float, near_sign: float,
            plate_min_h: float = 0.088, plate_thickness: float = 0.010, peg_bias: float = 0.003, pitch: float = 0.0, lean: float = 0.0):
    cam = plib.camera(obs, cam_name)
    P, rgb, ok, rng = plib.cloud(cam)
    slot_xy = np.asarray(slot_xy, float)[:2]
    d = np.asarray(d2, float)[:2]
    d = d / np.linalg.norm(d)
    perp = np.array([-d[1], d[0]]) * near_sign       # toward the camera's (near) rail
    h = P[..., 2] - float(rail_top_z)                # height above the rail tops
    rel = P[..., :2] - slot_xy
    s = rel @ d
    t = rel @ perp
    sat = plib.saturation(rgb)
    band = ok & (np.abs(s) < 0.09) & (np.abs(t - row_half) < 0.025)
    # plate: coloured, standing above/among the peg tops on the near rail line
    pm = band & (sat > 0.18) & (h > plate_min_h) & (h < 0.25)    # pegs stand <= 78 mm above the rails
    if pm.sum() < 40:
        raise RuntimeError(f"side view: plate not seen near the rail ({int(pm.sum())} px)")
    hb = float(np.percentile(h[pm], 3))
    low = pm & (h < hb + 0.025)
    sp = float(np.median(s[low]))
    # pegs on the near rail beside the plate (below the plate's lowest point)
    pg = band & (h > 0.025) & (h < 0.085) & (np.abs(s - sp) > 0.007)
    pts_s = s[pg]
    pts_h = h[pg]
    # the plate travels down the pegs' axis: compare where its rim will be with where the gap is at
    # the same height (pegs lean along the rails by `lean` = tan(tilt))
    lean_corr = float(lean) * (float(np.median(h[low])) - float(np.median(pts_h))) if len(pts_h) else 0.0
    if len(pts_s) < 20:
        raise RuntimeError("side view: no pegs below the plate")
    # 1-D clustering along the rail
    order = np.argsort(pts_s)
    ss = pts_s[order]
    groups, cur = [], [0]
    for i in range(1, len(ss)):
        if ss[i] - ss[i - 1] > 0.006:
            groups.append(cur)
            cur = []
        cur.append(i)
    groups.append(cur)
    pegs = []
    for gi in groups:
        if len(gi) < 8:
            continue
        seg = ss[gi]
        if seg[-1] - seg[0] > 0.02:                   # not one peg
            continue
        pegs.append(float(np.median(seg)))
    left = [p for p in pegs if p < sp]
    right = [p for p in pegs if p > sp]
    if not left or not right:
        raise RuntimeError(f"side view: no peg pair around the plate (pegs {np.round(np.array(pegs) * 1000, 0).tolist()}, plate {sp * 1000:.0f} mm)")
    # an oblique view sees the plate's near face and the near half of each peg: move both readings
    # onto their mid-planes / axes along the horizontal view direction
    cam_xy = plib.cam_matrix(cam)[:2, 3]
    v = slot_xy - cam_xy
    v = v / max(np.linalg.norm(v), 1e-6)
    vd = float(v @ d)
    sp = sp + np.sign(vd) * 0.5 * plate_thickness * min(1.0, abs(vd) / 0.3)
    left = [p + peg_bias * vd for p in left]
    right = [p + peg_bias * vd for p in right]
    a, b = max(left), min(right)
    if pitch > 0 and abs((b - a) - 2 * pitch) < 0.4 * pitch:      # one peg hidden (behind the plate)
        g1, g2 = a + 0.5 * pitch, b - 0.5 * pitch
        g = g1 if abs(g1 - sp) < abs(g2 - sp) else g2
        return {"view_d": vd, "plate_s": sp, "gap_s": g, "offset": g - sp + lean_corr, "pegs": pegs, "plate_bottom_h": hb,
                "gap_w": pitch, "inferred": True}
    if not (0.022 < b - a < 0.06):
        raise RuntimeError(f"side view: neighbours {a * 1000:.0f}/{b * 1000:.0f} mm are not one pitch apart")
    g = 0.5 * (a + b)
    return {"view_d": vd, "plate_s": sp, "gap_s": g, "offset": g - sp + lean_corr, "pegs": pegs, "plate_bottom_h": hb, "gap_w": b - a}


def plate_low(obs: dict, cam_name: str, slot_xy, d2, rail_top_z: float, row_half: float, near_sign: float,
              plate_s: float, slab: float = 0.008):
    """Lowest height above the rail tops of plate-coloured pixels in the plate's own slab near the
    near rail line: ~0-2 cm when the plate stands on the rails, ~6-7 cm when it sits on peg tops."""
    cam = plib.camera(obs, cam_name)
    P, rgb, ok, rng = plib.cloud(cam)
    slot_xy = np.asarray(slot_xy, float)[:2]
    d = np.asarray(d2, float)[:2]
    d = d / np.linalg.norm(d)
    perp = np.array([-d[1], d[0]]) * near_sign
    h = P[..., 2] - float(rail_top_z)
    rel = P[..., :2] - slot_xy
    s = rel @ d
    t = rel @ perp
    sat = plib.saturation(rgb)
    m = ok & (np.abs(s - plate_s) < slab) & (np.abs(t - row_half) < 0.03) & (h > 0.006) & (h < 0.2) & (sat > 0.18)
    if m.sum() < 15:
        return None
    return float(np.percentile(h[m], 3))
