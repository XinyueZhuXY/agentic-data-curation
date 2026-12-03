"""Pinch the cork plate by its overhanging rim (grasping-direct-ik recipe specialised to a thin
disc): approach horizontally toward the plate centre with the jaws closing across the plate's
thickness (vertical close axis), pre-orient at a stand-off, straight orientation-locked line in,
close, lift along the surface normal, then back away from the box stack and rise so the plate can
swing upright without touching the stack."""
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
    grasp_pose: dict
    grip_depth_m: float
    approach: list
    gripper_after: float
    evidence: str


def run(ctx: NodeContext, plate_center: dict, plate_radius: float, plate_top_z: float, box_points: dict = None,
        arm_id: int = 1, headings: list = (0, -15, -30, -45, -60), finger_reach: float = 0.012, min_clear: float = 0.008, min_depth: float = 0.014, standoffs: list = (0.09, 0.075, 0.062), via_up: float = 0.10, debug_obs: bool = False, approach_speed: float = 0.10, clear_cap: float = 0.025,
        grip_depth: float = 0.024, standoff: float = 0.07, open_width: float = 0.05, fast_step: float = 0.08,
        slow_step: float = 0.03, lift: float = 0.03, retreat: float = 0.17, rise: float = 0.13,
        close_settle: int = 6) -> Output:
    pc = plib.vec(plate_center) if isinstance(plate_center, dict) else np.asarray(plate_center, float)
    c = np.array([pc[0], pc[1], plate_top_z - 0.005])
    bp = np.asarray((box_points or {}).get("points") or np.zeros((0, 3)), dtype=np.float64).reshape(-1, 3)
    cands = []
    notes = []
    # IK is randomised and time-budgeted: a second, slightly more permissive pass before giving up
    passes = [(5.0, list(headings), list(standoffs)), (3.0, list(headings), list(standoffs)),
              (2.0, list(headings) + [15, 30], list(standoffs) + [0.05])]
    for margin, hds, sos in passes:
        for psi in hds:
            u = np.array([np.cos(np.radians(psi)), np.sin(np.radians(psi)), 0.0])
            rim = c - float(plate_radius) * u
            room = float(np.min(np.linalg.norm(bp[:, :2] - rim[:2], axis=1))) if len(bp) else 1.0
            depth = min(grip_depth, room - finger_reach - min_clear)
            if depth < min_depth:
                notes.append(f"psi {psi}: box {room * 1000:.0f} mm from the rim")
                continue
            G = c - (float(plate_radius) - depth) * u
            clear = room - depth - finger_reach
            for sgn in (1.0, -1.0):
                R = plib.tcp_rot(u, [0.0, 0.0, sgn])
                Tg = plib.frame(R, G)
                okg, whyg = plib.plan_ok(plib.plan(ctx, "joint", Tg, arm_id, 4), 0.004, 2.0, margin_deg=margin)
                if not okg:
                    notes.append(f"psi {psi} s{sgn:+.0f} grasp: {whyg}")
                    continue
                for so in sos:
                    Ts = plib.frame(R, G - so * u)
                    okl, whyl = plib.plan_ok(plib.plan(ctx, "joint", Ts, arm_id, 4), 0.004, 2.0, margin_deg=margin)
                    ok, why, p = False, whyl, None
                    if okl:
                        for vu in (via_up, 0.06, 0.035):     # swing in above the stack, then straight down
                            Th = Ts.copy()
                            Th[2, 3] += vu
                            p = plib.plan(ctx, "joint", Th, arm_id, 20)
                            ok, why = plib.plan_ok(p, 0.004, 2.0, margin_deg=margin)
                            if ok:
                                break
                    if ok:
                        # most box clearance first (capped), then the straightest heading, then the shorter move
                        score = -min(clear, clear_cap) * 100.0 + abs(psi) * 0.02 + 0.05 * plib.path_len(p)
                        cands.append((score, sgn, Tg, Ts, p, u, psi, clear, depth))
                        break
                    notes.append(f"psi {psi} s{sgn:+.0f} so {so}: {why}")
        if cands:
            break
    if not cands:
        raise RuntimeError("pinch: no heading both clear of the box and reachable: " + "; ".join(notes)[:400])
    cands.sort(key=lambda t: t[0])
    _, sgn, Tg, Ts, p, u, psi, clear, grip_depth = cands[0]
    ctx.tool("robot.set_grip", arm_id=arm_id, width_m=float(open_width), settle_steps=0)
    plib.execute(ctx, p, arm_id, fast_step)
    ok, why = plib.move(ctx, Ts, arm_id, "linear", step=fast_step * 0.6, n=10, settle=False)
    if not ok:
        ok, why = plib.move(ctx, Ts, arm_id, "joint", step=fast_step * 0.6, n=10, settle=False)
    plib.wait_still(ctx, arm_id)
    if debug_obs:
        ctx.tool("robot.get_observation")
        sp = ctx.tool("motion.get_robot_collision_spheres", arm_id=arm_id)
        here = plib.ee(ctx, arm_id)
        log.info("spheres", extra={"data": {"tcp": here.tolist(), "spheres": sp}})
    ok, why = plib.move(ctx, Tg, arm_id, "linear", step=slow_step, n=12, settle=True, lin_speed=approach_speed)
    if debug_obs:
        ctx.tool("robot.get_observation")
    if not ok:
        raise RuntimeError(f"pinch approach line refused: {why}")
    got = plib.ee(ctx, arm_id)
    dp, da = plib.pose_err(got, Tg)
    # where the hand actually closed along the approach (the hand's own reading), clipped to sense
    planned_depth = grip_depth
    grip_depth = float(np.clip(grip_depth + float((got[:3, 3] - Tg[:3, 3]) @ u), 0.008, 0.045))
    ctx.tool("robot.close_gripper", arm_id=arm_id, settle_steps=int(close_settle))
    Tl = got.copy()
    Tl[2, 3] += lift
    plib.move(ctx, Tl, arm_id, "linear", step=slow_step, n=8, settle=False, lin_speed=approach_speed)
    # back away from the stack and rise; the first of these the arm can take
    ok, why = False, ""
    for back, up in ((retreat, rise), (0.12, rise), (0.08, rise), (0.12, 0.08), (0.05, 0.10)):
        Tr = got.copy()
        Tr[:3, 3] += -back * u + np.array([0.0, 0.0, up])
        ok, why = plib.move(ctx, Tr, arm_id, "linear", step=fast_step, n=12, settle=False)
        if not ok:
            ok, why = plib.move(ctx, Tr, arm_id, "joint", step=fast_step, n=12, settle=False)
        if ok:
            break
    if not ok:
        raise RuntimeError(f"retreat with plate refused: {why}")
    gr = ctx.tool("robot.get_gripper", arm_id=arm_id)
    frac = float(gr.get("position", -1.0)) if isinstance(gr, dict) else float(gr)
    ev = (f"pinch heading {psi} deg depth {planned_depth * 1000:.0f}->{grip_depth * 1000:.0f} mm (box clearance {clear * 1000:.0f} mm) sign {sgn:+.0f}, landed {dp * 1000:.1f} mm/{da:.1f} deg from grasp; gripper {frac:.3f} after lift")
    log.info(ev, extra={"data": {"gripper": gr}})
    if 0 <= frac < 0.05:
        raise RuntimeError(f"pinch missed: gripper closed to {frac:.3f} (nothing between the jaws)")
    return {"route": "grasped", "grasp_pose": plib.pose(got), "grip_depth_m": float(grip_depth),
            "approach": u.tolist(), "gripper_after": frac, "evidence": ev}
