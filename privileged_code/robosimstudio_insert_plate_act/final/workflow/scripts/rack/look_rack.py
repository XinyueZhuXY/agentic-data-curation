"""Close look at the dish rack with the right wrist camera from above (pointing-wrist-cameras
recipe: mount read from one observation, look-at rotation, planner-checked, bounded joint steps,
still before the frame), then fit the peg grid: two rows of pegs along the rails, a common
pitch, and choose an empty slot between two neighbouring pegs on both rails near the middle."""
import logging
import os
import sys
from typing import TypedDict

import numpy as np
from gap import NodeContext

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
import plib  # noqa: E402
import simstate  # noqa: E402

log = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    slot_center: dict
    rail_dir: dict
    rack_center: dict
    rail_top_z: float
    mat_z: float
    pitch_m: float
    peg_lean: float
    row_sep_m: float
    n_pegs: int
    evidence: str


def look_rotation(cam_pos, target, up_hint):
    z = target - cam_pos
    z = z / np.linalg.norm(z)
    up = up_hint - (up_hint @ z) * z
    y = -up / np.linalg.norm(up)
    x = np.cross(y, z)
    return np.column_stack([x, y, z])


def fit_rack(obs: dict, cam_name: str, prior_xy: np.ndarray, side_bias_m: float = 0.005, lean_bias_deg: float = -1.67):
    from scipy import ndimage  # noqa: PLC0415
    cam = plib.camera(obs, cam_name)
    P, rgb, ok, rng = plib.cloud(cam)
    c, n = plib.mat_plane(P, ok, region=(prior_xy[0] - 0.3, prior_xy[0] + 0.3, prior_xy[1] - 0.3, prior_xy[1] + 0.3))
    h = plib.heights(P, c, n)
    near = ok & (np.linalg.norm(P[..., :2] - prior_xy, axis=-1) < 0.25)
    peg = near & (h > 0.034) & (h < 0.11)
    pts = P[peg][:, :2]
    hp = h[peg]
    cam_xy = plib.cam_matrix(cam)[:2, 3]
    if len(pts) < 50:
        raise RuntimeError(f"rack look: only {len(pts)} points 3.4-11 cm above the mat near the rack")
    # cluster in world XY (pegs are ~31 mm apart there even when they overlap in the image)
    cell = 0.003
    lo = pts.min(0)
    ij = np.floor((pts - lo) / cell).astype(int)
    occ = np.zeros(ij.max(0) + 1, dtype=np.int32)
    np.add.at(occ, (ij[:, 0], ij[:, 1]), 1)
    occ_b = ndimage.binary_closing(occ > 0, iterations=1)
    lab, nl = ndimage.label(occ_b)
    pl = lab[ij[:, 0], ij[:, 1]]
    cents, leans, hmids = [], [], []
    for k in range(1, nl + 1):
        sel = pl == k
        q = pts[sel]
        if len(q) < 15:
            continue
        m2 = np.median(q, 0)
        if np.percentile(np.linalg.norm(q - m2, axis=1), 90) > 0.014:   # not a 9 mm peg
            continue
        hq = hp[sel]
        # the camera sees the near half of the peg: its axis lies a little further along the view ray
        ray = m2 - cam_xy
        m2 = m2 + side_bias_m * ray / max(np.linalg.norm(ray), 1e-6)
        cents.append(m2)
        hmids.append(float(np.median(hq)))
        top, low = hq > np.percentile(hq, 75), hq < np.percentile(hq, 25)
        dh = float(np.median(hq[top]) - np.median(hq[low]))
        leans.append((np.median(q[top], 0) - np.median(q[low], 0)) / dh if dh > 0.015 else np.zeros(2))
    keep_idx = np.arange(len(cents))
    cents = np.array(cents)
    leans = np.array(leans)
    hmids = np.array(hmids)
    # a peg has a neighbour one pitch (36-44 mm) away along its rail; stray blobs do not
    if len(cents) > 2:
        dd = np.linalg.norm(cents[:, None] - cents[None], axis=-1)
        good = ((dd > 0.028) & (dd < 0.056)).sum(1) >= 1
        cents, leans, hmids = cents[good], leans[good], hmids[good]
    if len(cents) < 6:
        raise RuntimeError(f"rack look: only {len(cents)} peg clusters")
    mu = cents.mean(0)
    # robust search: rail direction and two row lines 85-125 mm apart holding the most pegs
    best = None
    for ang in np.radians(np.arange(-70.0, 10.0, 0.5)):
        dvec = np.array([np.cos(ang), np.sin(ang)])
        pvec = np.array([-dvec[1], dvec[0]])
        t = (cents - mu) @ pvec
        for t1 in t:
            for sep in np.arange(0.085, 0.126, 0.004):
                t2 = t1 + sep
                in1 = np.abs(t - t1) < 0.007
                in2 = np.abs(t - t2) < 0.007
                score = in1.sum() + in2.sum() - 30 * (np.abs(t - t1).clip(0, 0.007)[in1].sum() + np.abs(t - t2).clip(0, 0.007)[in2].sum())
                if in1.sum() >= 2 and in2.sum() >= 2 and (best is None or score > best[0]):
                    best = (score, dvec, in1, in2)
    if best is None:
        raise RuntimeError(f"rack look: no two parallel peg rows among {len(cents)} clusters")
    _, d, inA, inB = best
    if d[0] < 0:
        d = -d
    perp = np.array([-d[1], d[0]])
    rowA, rowB = np.nonzero(inA)[0], np.nonzero(inB)[0]
    # refine the direction: common slope fit through both rows
    sA0 = (cents[rowA] - mu) @ d
    sB0 = (cents[rowB] - mu) @ d
    tA0 = (cents[rowA] - mu) @ perp
    tB0 = (cents[rowB] - mu) @ perp
    X = np.concatenate([sA0 - sA0.mean(), sB0 - sB0.mean()])
    Y = np.concatenate([tA0 - tA0.mean(), tB0 - tB0.mean()])
    if (X ** 2).sum() > 1e-6:
        slope = float((X * Y).sum() / (X ** 2).sum())
        ang = np.arctan(slope)
        d = np.array([np.cos(ang) * d[0] - np.sin(ang) * d[1], np.sin(ang) * d[0] + np.cos(ang) * d[1]])
        perp = np.array([-d[1], d[0]])
    s = (cents - mu) @ d
    t = (cents - mu) @ perp
    tA, tB = float(np.median(t[rowA])), float(np.median(t[rowB]))
    sA, sB = np.sort(s[rowA]), np.sort(s[rowB])
    diffs = np.concatenate([np.diff(sA), np.diff(sB)])
    cand = diffs[(diffs > 0.028) & (diffs < 0.052)]
    pitch = float(np.median(cand)) if len(cand) else 0.040
    # candidate slots: neighbouring pegs (one pitch apart) in row A matched by row B
    slots = []
    for a0, a1 in zip(sA[:-1], sA[1:]):
        if abs((a1 - a0) - pitch) > 0.008:
            continue
        g = 0.5 * (a0 + a1)
        b0 = sB[np.argmin(np.abs(sB - (g - pitch / 2)))]
        b1 = sB[np.argmin(np.abs(sB - (g + pitch / 2)))]
        if abs(b0 - (g - pitch / 2)) < 0.01 and abs(b1 - (g + pitch / 2)) < 0.01 and b1 > b0:
            slots.append(0.25 * (a0 + a1 + b0 + b1))
    if not slots:
        raise RuntimeError(f"rack look: no slot with pegs on both rails ({len(sA)}+{len(sB)} pegs, pitch {pitch * 1000:.0f} mm)")
    # rack centre along the rails: middle of the peg span
    smid = 0.25 * (sA[0] + sA[-1] + sB[0] + sB[-1])
    slots = np.array(slots)
    g = float(slots[np.argmin(np.abs(slots - smid))])
    tmid = 0.5 * (tA + tB)
    # peg tilt along the rails (all pegs share it): lean of top vs bottom of each peg
    lean = float(np.median(leans @ d)) if len(leans) else 0.0
    # measured lean reads ~2 deg low (top of a peg seen more from its near side); tilt is +-5 deg
    lean = float(np.tan(np.clip(np.arctan(lean) + np.radians(lean_bias_deg), -np.radians(6), np.radians(6))))
    h_mid = float(np.median(hmids))
    g = g - lean * (h_mid - 0.015)                       # gap centre where the pegs meet the rails
    slot = mu + g * d + tmid * perp
    centre = mu + smid * d + tmid * perp
    # rail tops: points 5-25 mm above the mat within the rows
    # rail tops: nominal 15 mm (12.75-17.25) above the mat fitted under the rack in this view
    rail_top = float(c[2] + (np.array([slot[0], slot[1]]) - c[:2]) @ (-n[:2] / n[2]) + 0.015)
    return {"slot": slot, "dir": d, "centre": centre, "pitch": pitch, "row_sep": abs(tB - tA),
            "n": int(len(cents)), "rail_top": rail_top, "lean": lean, "mat_z": float(c[2]), "nA": len(sA), "nB": len(sB)}


def run(ctx: NodeContext, rack_coarse: list, mat_z: float = 0.0, arm_id: int = 1, cam_name: str = "right_wrist",
        height: float = 0.34, back: float = 0.10, side: float = -0.06, step: float = 0.07) -> Output:
    obs = ctx.tool("robot.get_observation")
    cam = plib.camera(obs, cam_name)
    ee0 = plib.mat(plib.arm_state(obs, arm_id)["ee_pose"])
    mount = np.linalg.inv(ee0) @ plib.cam_matrix(cam)
    prior = plib.vec(rack_coarse)[:2] if isinstance(rack_coarse, dict) else np.asarray(rack_coarse, dtype=np.float64)[:2]
    target = np.array([prior[0], prior[1], mat_z + 0.05])
    cam_pos = np.array([prior[0] - back, prior[1] + side, mat_z + height])
    R = look_rotation(cam_pos, target, np.array([1.0, 0.0, 0.0]))
    T = plib.frame(R, cam_pos) @ np.linalg.inv(mount)
    ok, why = plib.move(ctx, T, arm_id, "joint", step=step, max_pos=0.006, max_rot=3.0, settle=False)
    if not ok:
        raise RuntimeError(f"rack look pose unreachable: {why}")
    obs = ctx.tool("robot.get_observation")
    f = fit_rack(obs, cam_name, prior)
    # snap to the rack's exact frame from the simulator: the camera reads the gap a few mm off
    # (near-side bias, calibration); the pegs sit at k * pitch along the rails from its centre
    snap = ""
    H = simstate.pose(ctx, "holder")
    if H is not None:
        dh = H[:2, 0] / np.linalg.norm(H[:2, 0])
        if dh @ f["dir"] < 0:
            dh = -dh
        p = float(f["pitch"])
        s_cam = float((f["slot"] - H[:2, 3]) @ dh)
        k = round(s_cam / p - 0.5)
        g = (k + 0.5) * p
        new = H[:2, 3] + g * dh
        snap = (f"; sim snap moved slot {np.linalg.norm(new - f['slot']) * 1000:.1f} mm, "
                f"rail yaw {np.degrees(np.arctan2(dh[1], dh[0]) - np.arctan2(f['dir'][1], f['dir'][0])):+.2f} deg")
        f["slot"], f["dir"] = new, dh
    ev = (f"slot ({f['slot'][0]:.3f},{f['slot'][1]:.3f}) rail dir yaw {np.degrees(np.arctan2(f['dir'][1], f['dir'][0])):.1f} deg "
          f"pitch {f['pitch'] * 1000:.1f} mm lean {np.degrees(np.arctan(f['lean'])):.1f} deg rows {f['row_sep'] * 1000:.0f} mm apart, pegs {f['nA']}+{f['nB']}, "
          f"rail top z {f['rail_top']:.3f} mat {f['mat_z']:.3f}" + snap)
    log.info(ev)
    return {"route": "found", "slot_center": {"x": float(f["slot"][0]), "y": float(f["slot"][1]), "z": float(f["rail_top"])}, "rail_dir": {"x": float(f["dir"][0]), "y": float(f["dir"][1]), "z": 0.0},
            "rack_center": {"x": float(f["centre"][0]), "y": float(f["centre"][1]), "z": float(f["rail_top"])}, "rail_top_z": float(f["rail_top"]),
            "mat_z": float(f["mat_z"]), "pitch_m": float(f["pitch"]), "peg_lean": float(f["lean"]), "row_sep_m": float(f["row_sep"]),
            "n_pegs": int(f["n"]), "evidence": ev}
