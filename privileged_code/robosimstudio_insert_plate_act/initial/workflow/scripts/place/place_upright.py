"""Stand the held plate upright in the chosen rack slot: turn it so it hangs below the jaws with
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

log = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    release_pose: dict
    evidence: str


def run(ctx: NodeContext, slot_center: dict, rail_dir: dict, rail_top_z: float, plate_radius: float,
        grip_depth_m: float, row_sep_m: float = 0.105, peg_lean: float = 0.0, tilt_with_pegs: bool = True, debug_obs: bool = False, search_offsets: list = (0.0, 0.006, -0.006, 0.012, -0.012), retry_lift: float = 0.035, stall_m: float = 0.009, arm_id: int = 1, peg_clear: float = 0.10,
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
    if debug_obs:
        ctx.tool("robot.get_observation")
    # descend along the peg axis; if the rim catches a peg top (the hand stops short), back up,
    # shift along the rails and try again (compliant search, the gap is only ~2 cm wide)
    tries = []
    got = None
    for k, off in enumerate(search_offsets):
        shift = np.array([d[0], d[1], 0.0]) * off
        Tpk = Tp.copy()
        Tpk[:3, 3] += shift
        if k > 0:
            Tak = Tpk.copy()
            Tak[:3, 3] += retry_lift * up
            plib.move(ctx, Tak, arm_id, "linear", step=slow_step, n=8, settle=False, lin_speed=descend_speed)
        ok, why = plib.move(ctx, Tpk, arm_id, "linear", step=slow_step, n=12, settle=True, lin_speed=descend_speed)
        if not ok:
            tries.append(f"{off * 1000:+.0f}mm refused")
            continue
        got = plib.ee(ctx, arm_id)
        short = float((got[:3, 3] - Tpk[:3, 3]) @ up)
        tries.append(f"{off * 1000:+.0f}mm short {short * 1000:.0f}")
        if short < stall_m:
            Tp = Tpk
            break
    if got is None:
        raise RuntimeError(f"descent into slot refused: {why}")
    log.info("descent tries: " + ", ".join(tries))
    dp, da = plib.pose_err(got, Tp)
    ctx.tool("robot.open_gripper", arm_id=arm_id, settle_steps=int(open_settle))
    To = got.copy()
    To[2, 3] += out_lift
    plib.move(ctx, To, arm_id, "linear", step=fast_step, n=8, settle=False)
    ev = (f"tries [{', '.join(tries)}]; peg lean {np.degrees(th):.1f} deg; tilt {phi} deg side {cs:+.0f} sign {sgn:+.0f}; hang {hang * 1000:.0f} mm sag {sag * 1000:.1f} mm; released at z {got[2, 3]:.3f} "
          f"({dp * 1000:.1f} mm / {da:.1f} deg from command)")
    log.info(ev)
    return {"route": "placed", "release_pose": plib.pose(got), "evidence": ev}
