"""Carry the held plate above the chosen slot and line it up with the gap by looking.

Stand the held plate upright in the chosen rack slot: turn it so it hangs below the jaws with
its face across the rails (jaw close axis along the rails), carry it above the slot with the rim
clear of the peg tops, lower it straight down between the pegs until the rim is just above the
rails, open, and lift the hand straight out."""
import logging
import os
import sys
from typing import TypedDict

import numpy as np
from gap import NodeContext

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
import plib  # noqa: E402
import sidealign  # noqa: E402
import simstate  # noqa: E402

log = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    release_pose: dict
    above_pose: dict
    peg_axis: dict
    plate_target: dict
    plate_normal: dict
    align_offset_mm: float
    evidence: str


def run(ctx: NodeContext, slot_center: dict, rail_dir: dict, rail_top_z: float, plate_radius: float,
        grip_depth_m: float, row_sep_m: float = 0.105, pitch_m: float = 0.04, peg_lean: float = 0.0, tilt_with_pegs: bool = True, side_cam: str = "left_wrist", align_iters: int = 5, align_tol: float = 0.0015, max_shift: float = 0.02, arm_id: int = 1, peg_clear: float = 0.13,
        release_gap: float = 0.004, tilts: list = (35, 40, 45, 50, 55, 60, 65, 70), fast_step: float = 0.05, slow_step: float = 0.035, out_lift: float = 0.08,
        open_settle: int = 4, descend_speed: float = 0.15) -> Output:
    rd = plib.vec(rail_dir) if isinstance(rail_dir, dict) else np.asarray(rail_dir, float)
    d = np.array([rd[0], rd[1], 0.0])
    d /= np.linalg.norm(d)
    R2 = float(plate_radius)
    hang = 2.0 * R2 - float(grip_depth_m)                  # TCP to the plate's lowest rim point
    inner = max(0.5 * float(row_sep_m) - 0.009, 0.02)        # rail inner face half-gap
    sag = R2 - np.sqrt(max(R2 * R2 - inner * inner, 0.0))   # rim dips this far between the rails
    sc = plib.vec(slot_center) if isinstance(slot_center, dict) else np.asarray(slot_center, float)
    cross = np.array([-d[1], d[0], 0.0])
    th = float(np.arctan(peg_lean)) if tilt_with_pegs else 0.0
    up = np.array([np.sin(th) * d[0], np.sin(th) * d[1], np.cos(th)])   # the pegs' axis
    from scipy.spatial.transform import Rotation  # noqa: PLC0415
    Rtilt = Rotation.from_rotvec(th * cross).as_matrix()                 # turns +z onto the peg axis
    base = np.array([sc[0], sc[1], float(rail_top_z)])
    C = base + (R2 - sag + release_gap) * up                              # plate centre at release
    cands = []
    notes = []
    for phi in tilts:
        for sgn in (-1.0, 1.0):
            for cs in (1.0, -1.0):
                a = np.cos(np.radians(phi)) * np.array([0.0, 0.0, -1.0]) + np.sin(np.radians(phi)) * cs * cross
                R = Rtilt @ plib.tcp_rot(a, sgn * d)
                a = Rtilt @ a
                Tp = plib.frame(R, C - (R2 - float(grip_depth_m)) * a)
                Ta = Tp.copy()
                Ta[:3, 3] += peg_clear * up
                okp, whyp = plib.plan_ok(plib.plan(ctx, "joint", Tp, arm_id, 4), 0.004, 2.0)
                if not okp:
                    notes.append(f"phi {phi} s{sgn:+.0f}c{cs:+.0f}: {whyp}")
                    continue
                p = plib.plan(ctx, "joint", Ta, arm_id, 24)
                ok, why = plib.plan_ok(p, 0.004, 2.0)
                if ok:
                    cands.append((plib.path_len(p) + 0.01 * phi, sgn, R, Ta, Tp, p, phi, cs))
                else:
                    notes.append(f"phi {phi} s{sgn:+.0f}c{cs:+.0f} above: {why}")
        if cands:
            break
    if not cands:
        raise RuntimeError("place: no reachable hanging pose: " + "; ".join(notes)[:500])
    cands.sort(key=lambda t: t[0])
    _, sgn, R, Ta, Tp, p, phi, cs = cands[0]
    plib.execute(ctx, p, arm_id, fast_step)
    plib.wait_still(ctx, arm_id)
    # put the held plate exactly where it should be from its true pose: however it sits in the jaws
    # (grip depth, slip, twist), move the hand rigidly so the plate's centre is on the slot's axis
    # `peg_clear` above its release height and its face is square to the rails, leaning with the pegs
    shifts = []
    total = 0.0
    base = np.array([sc[0], sc[1], float(rail_top_z)])
    C_rel = base + (R2 - sag + release_gap) * up
    n_des = Rtilt @ np.array([d[0], d[1], 0.0])
    for it in range(int(align_iters)):
        Pp, _w = simstate.wait_plate_still(ctx, max_steps=16)
        if Pp is None:
            shifts.append("no plate pose")
            break
        # correct the COMMANDED pose (a loaded arm settles a steady few mm short of each command)
        Tn, desc = simstate.plate_correction(Ta, Pp, C_rel + peg_clear * up, n_des, np.array([d[0], d[1], 0.0]), up)
        shifts.append(desc)
        if Tn is None:
            break
        ok_m, why_m = plib.move(ctx, Tn, arm_id, "linear", step=slow_step, n=8, settle=True, lin_speed=0.08)
        if not ok_m:
            ok_m, why_m = plib.move(ctx, Tn, arm_id, "joint", step=slow_step, n=12, settle=True)
        if not ok_m:
            shifts.append(f"correction refused ({why_m[:40]})")
            break
        Ta = Tn
    Tp = Ta.copy()
    Tp[:3, 3] -= peg_clear * up
    ev = (f"peg lean {np.degrees(th):.1f} deg; tilt {phi} deg side {cs:+.0f} sign {sgn:+.0f}; hang {hang * 1000:.0f} mm "
          f"sag {sag * 1000:.1f} mm; plate pose errors [{', '.join(shifts)}] mm, moved {total * 1000:+.1f} mm")
    log.info(ev)
    return {"route": "aligned", "release_pose": plib.pose(Tp), "above_pose": plib.pose(Ta), "peg_axis": {"x": float(up[0]), "y": float(up[1]), "z": float(up[2])},
            "plate_target": {"x": float(C_rel[0]), "y": float(C_rel[1]), "z": float(C_rel[2])},
            "plate_normal": {"x": float(n_des[0]), "y": float(n_des[1]), "z": float(n_des[2])},
            "align_offset_mm": float(total * 1000), "evidence": ev}
