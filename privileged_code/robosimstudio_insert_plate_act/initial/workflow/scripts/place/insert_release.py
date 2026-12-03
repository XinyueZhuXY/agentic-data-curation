"""Lower the aligned plate along the pegs' axis onto the rails, check by looking that it went down
between the pegs, open, and lift the hand straight out.  If the rim catches a peg top (the hand
stops short) or the plate is seen still up on the peg tops, back up, look again from the side
camera, slide along the rails by what it reads, and try again."""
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
    evidence: str


def run(ctx: NodeContext, release_pose: dict, above_pose: dict, peg_axis: dict, rail_dir: dict, slot_center: dict,
        rail_top_z: float, plate_target: dict = None, plate_normal: dict = None, plate_radius: float = 0.09, grip_depth_m: float = 0.024, row_sep_m: float = 0.105, pitch_m: float = 0.04, peg_lean: float = 0.0, arm_id: int = 1,
        side_cam: str = "left_wrist", attempts: int = 4, blind_offsets: list = (-0.005, 0.005, -0.010, 0.010),
        stall_m: float = 0.012, low_ok_m: float = 0.030, slow_step: float = 0.035, fast_step: float = 0.06,
        descend_speed: float = 0.08, out_lift: float = 0.08, open_settle: int = 4, settle_steps: int = 12, first_drop: float = 0.012,
        step_drop: float = 0.015, step_speed: float = 0.08, step_stall_m: float = 0.010, settle_lean_deg: float = 3.0, pre_rem: float = 0.055, final_speed: float = 0.04, settle_max_steps: int = 120) -> Output:
    Tp = plib.mat(release_pose)
    Ta = plib.mat(above_pose)
    up = plib.vec(peg_axis)
    d = plib.vec(rail_dir)
    d = np.array([d[0], d[1], 0.0]) / np.linalg.norm(d[:2])
    sc = plib.vec(slot_center)
    base = np.array([sc[0], sc[1], float(rail_top_z)])
    inner = max(0.5 * float(row_sep_m) - 0.009, 0.02)
    sag_est = float(plate_radius) - float(np.sqrt(max(float(plate_radius) ** 2 - inner ** 2, 0.0)))
    perp_y = np.array([-d[1], d[0]])
    near_sign = 1.0 if perp_y[1] >= 0 else -1.0
    row_half = 0.5 * float(row_sep_m)
    tries = []
    got = None
    blind = list(blind_offsets)
    for k in range(int(attempts)):
        if k > 0:
            # back up above the pegs and look again
            plib.move(ctx, Ta, arm_id, "linear", step=slow_step, n=8, settle=True, lin_speed=descend_speed)
            Pp, _w = simstate.wait_plate_still(ctx, max_steps=16)
            if Pp is not None and plate_target is not None:
                here = plib.ee(ctx, arm_id)
                span = float((Ta[:3, 3] - Tp[:3, 3]) @ up)
                Tn, desc = simstate.plate_correction(Ta, Pp, plib.vec(plate_target) + span * up, plib.vec(plate_normal), d, up)
                tries.append(f"realign {desc}")
                if Tn is None:                        # it sits right yet it caught: nudge blindly
                    off = blind.pop(0) if blind else 0.0
                    Tn = Ta.copy()
                    Tn[:3, 3] += d * off
                    tries.append(f"nudge {off * 1000:+.0f}")
                Ta = Tn
                Tp = Tn.copy()
                Tp[:3, 3] -= span * up
            else:
                off = blind.pop(0) if blind else 0.0
                Ta[:3, 3] += d * off
                Tp[:3, 3] += d * off
                tries.append(f"blind {off * 1000:+.0f}")
            plib.move(ctx, Ta, arm_id, "linear", step=slow_step, n=6, settle=True, lin_speed=0.08)
        # 1) to just above the peg tops; 2) let the plate stop swinging in the jaws (it pendulums along the
        # rails after every start/stop), one last centring along the rails from its true pose, still again;
        # 3) one slow continuous move down between the pegs (no stop-start to re-excite the swing)
        span = float((Ta[:3, 3] - Tp[:3, 3]) @ up)
        stalled, ok, why, short = False, True, "", 0.0
        T1 = Tp.copy()
        T1[:3, 3] += min(pre_rem, span) * up
        ok, why = plib.move(ctx, T1, arm_id, "linear", step=slow_step, n=8, settle=True, lin_speed=descend_speed)
        if ok and plate_target is not None:
            Pp, _w = simstate.wait_plate_still(ctx, max_steps=20)
            if Pp is not None:
                _Tn, desc = simstate.plate_correction(T1, Pp, plib.vec(plate_target) + min(pre_rem, span) * up,
                                                      plib.vec(plate_normal), d, up, tol_along=0.0012,
                                                      tol_deg=90.0, tol_cross=1.0, tol_up=1.0)
                if _Tn is not None:
                    shift = float((_Tn[:3, 3] - T1[:3, 3]) @ d)
                    for T_ in (Tp, Ta, T1):
                        T_[:3, 3] += shift * d
                    plib.move(ctx, T1, arm_id, "linear", step=slow_step, n=4, settle=True, lin_speed=0.03)
                    simstate.wait_plate_still(ctx, max_steps=16)
                    tries.append(f"pre-fix {shift * 1000:+.1f}")
        if ok:
            ok, why = plib.move(ctx, Tp, arm_id, "linear", step=slow_step, n=10, settle=True, lin_speed=final_speed)
            if ok:
                got = plib.ee(ctx, arm_id)
        if not ok:
            tries.append(f"refused ({why[:40]})")
            continue
        got = plib.ee(ctx, arm_id)
        short = float((got[:3, 3] - Tp[:3, 3]) @ up)
        if stalled or short >= stall_m:
            tries.append(f"caught {short * 1000:.0f}")
            continue
        # the hand got down: is the plate down too (not slipped up in the jaws onto the peg tops)?
        Pp = simstate.pose(ctx, "plate")
        low = None
        if Pp is not None:
            low = float(Pp[2, 3] - (float(plate_radius) - sag_est) - float(rail_top_z))   # rim height above the rails at its lowest
        tries.append(f"down, plate bottom {('%.0f mm' % (low * 1000)) if low is not None else 'unknown'}")
        if low is None or low < low_ok_m:
            break
    if got is None:
        raise RuntimeError(f"descent into slot refused: {why}")
    dp, da = plib.pose_err(got, Tp)
    # lean the standing plate a few degrees about its own centre so that, once let go, it settles
    # against one peg instead of balancing upright on the rails (a balanced plate keeps rocking)
    if settle_lean_deg > 0 and got is not None:
        from scipy.spatial.transform import Rotation  # noqa: PLC0415
        a = got[:3, 2]
        C = got[:3, 3] + (float(plate_radius) - float(grip_depth_m)) * a
        cross = np.array([-d[1], d[0], 0.0])
        sgn = 1.0 if float(peg_lean) >= 0 else -1.0
        Rr = Rotation.from_rotvec(np.radians(settle_lean_deg) * sgn * cross).as_matrix()
        Tl = got.copy()
        Tl[:3, :3] = Rr @ got[:3, :3]
        Tl[:3, 3] = C + Rr @ (got[:3, 3] - C)
        okl, _ = plib.move(ctx, Tl, arm_id, "linear", step=slow_step, n=4, settle=False, lin_speed=0.05)
        tries.append("leaned" if okl else "lean refused")
    ctx.tool("robot.open_gripper", arm_id=arm_id, settle_steps=int(open_settle))
    To = got.copy()
    To[2, 3] += out_lift
    plib.move(ctx, To, arm_id, "linear", step=fast_step, n=8, settle=False)
    waited = 0
    while waited < int(settle_max_steps):
        if simstate.success(ctx):
            break
        ctx.tool("robot.wait_steps", steps=4)
        waited += 4
    tries.append(f"settled {waited} steps")
    ev = f"tries [{', '.join(tries)}]; released at z {got[2, 3]:.3f} ({dp * 1000:.1f} mm / {da:.1f} deg from command)"
    log.info(ev)
    return {"route": "placed", "release_pose": plib.pose(got), "evidence": ev}
