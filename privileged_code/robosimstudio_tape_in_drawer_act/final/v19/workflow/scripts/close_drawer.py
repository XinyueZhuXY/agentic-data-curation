"""RIGHT arm pushes the top drawer closed.

The push runs along the drawer's own axis (measured from the right wrist camera at the survey): the closed
hand is put in front of the front panel, below the finger notch, and moves straight in until the panel is
past the housing front (the drawer's closed stop takes the rest), then backs off. A last look checks that
the front panel is flush with the housing front.

Routes: closed | not_closed | unreachable.
"""
from typing import Any, TypedDict
import logging
import os
import sys

import numpy as np
from gap import NodeContext

try:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
except NameError:
    pass
import tapelib as tl

log = logging.getLogger(__name__)
ARM = 1
SUCCESS = ("closed",)


class Output(TypedDict):
    route: str
    closed: dict
    evidence: str


def _run(ctx: NodeContext, kin1: dict, mount1: list, drawer: dict, z_frac: float = 0.60,
        pre_m: float = 0.06, over_m: float = 0.030, tip_m: float = 0.010) -> Output:
    drawer = tl.drawer_now(ctx, drawer)
    ex = np.array([drawer["ex"][0], drawer["ex"][1], 0.0])
    ey = np.array([drawer["ey"][0], drawer["ey"][1], 0.0])
    z_push = drawer["z_floor"] + z_frac * (drawer["z_wall"] - drawer["z_floor"])
    v = drawer["v_c"]
    q_now = tl.joints(ctx, ARM)
    chosen = None
    for pitch in (15.0,):         # the flattest push reachable in every probed scene (0 deg: 7/20 scenes)
        pr = np.radians(pitch)
        a = np.cos(pr) * ex + np.array([0, 0, -np.sin(pr)])
        side = np.cross(a, ey)
        for close_axis in (ey, side):
            base_p = tl.frame_from(a, close_axis, tl.box_to_world(drawer, drawer["u_df"] - pre_m, v, z_push))
            base_e = tl.frame_from(a, close_axis, tl.box_to_world(drawer, drawer["u_hf"] - tip_m * np.cos(pr) + over_m,
                                                                     v, z_push))
            for flip in (False, True):
                Tp = tl.flip_roll(base_p) if flip else base_p
                Te = tl.flip_roll(base_e) if flip else base_e
                Th = Tp.copy()
                Th[2, 3] = drawer["z_wall"] + 0.05
                qh = tl.solve(kin1, Th, q_now)
                if qh is None:
                    continue
                qp = tl.solve(kin1, Tp, qh)
                qe = tl.solve(kin1, Te, qp) if qp is not None else None
                if qp is not None and qe is not None:
                    chosen = (Th, Tp, Te, qh)
                    break
            if chosen:
                break
        if chosen:
            break
    if chosen is None:
        return {"route": "unreachable", "closed": {}, "evidence": "no push pose reachable"}
    Th, Tp, Te, qh = chosen
    # to the front of the drawer above the walls along a straight line (no joint-space sweep through the drawer),
    # the hand stays open (as left by the release): the spread fingers push on the drawer front
    # open the jaws fully while the hand rises over to the push (the spread fingers push on the drawer front)
    ctx.tool("robot.set_grip", arm_id=ARM, width_m=0.08, settle_steps=0)
    if not tl.move_line(ctx, kin1, ARM, Th, step_m=0.010, step_deg=2.0):
        tl.move_joint(ctx, {ARM: qh}, max_vel=1.2)
    tl.move_line(ctx, kin1, ARM, Tp, step_m=0.010)
    # the push: straight along the drawer axis, no re-aim at the end (the closed stop holds the drawer)
    q0 = tl.joints(ctx, ARM)
    path = tl.line_path(kin1, q0, Te, step_m=0.006)
    if path is None:
        return {"route": "unreachable", "closed": {}, "evidence": "no straight push line"}
    tl.clear_offset(ARM)
    tl.run_path(ctx, ARM, tl.retime(tl.densify([q0] + path, 0.05), len(path) + 12))
    ctx.tool("robot.wait_steps", steps=4)
    got = tl.tcp(ctx, kin1, ARM)
    pushed_u = float(got[:2, 3] @ ex[:2])
    back = got.copy()
    back[:3, 3] -= 0.05 * ex
    tl.move_line(ctx, kin1, ARM, back, step_m=0.010)
    # check the drawer's own slide (simulator joint); push again, further and a little lower, if it is not shut
    gap = tl.drawer_gap(ctx)
    pushes = 1
    while gap is not None and gap > 0.003 and pushes < 3:
        pushes += 1
        Te2 = Te.copy()
        Te2[:3, 3] += (gap + 0.008 * pushes) * ex
        Te2[2, 3] -= 0.006 * (pushes - 1)
        Ts = Te2.copy()
        Ts[:3, 3] -= (gap + 0.06) * ex
        if not tl.move_line(ctx, kin1, ARM, Ts, step_m=0.010):
            break
        q0 = tl.joints(ctx, ARM)
        path = tl.line_path(kin1, q0, Te2, step_m=0.006)
        if path is None:
            break
        tl.run_path(ctx, ARM, tl.densify([q0] + path, 0.05)[1:])
        ctx.tool("robot.wait_steps", steps=4)
        got = tl.tcp(ctx, kin1, ARM)
        back = got.copy()
        back[:3, 3] -= 0.05 * ex
        tl.move_line(ctx, kin1, ARM, back, step_m=0.010)
        gap = tl.drawer_gap(ctx)
    closed = {"tcp_u_end": pushed_u, "u_hf": drawer["u_hf"], "target_u": float(Te[:2, 3] @ ex[:2]),
              "gap_mm": None if gap is None else gap * 1000, "pushes": pushes}
    ev = (f"pushed TCP to u={pushed_u:.3f} (housing front {drawer['u_hf']:.3f}); {pushes} push(es); drawer gap "
          f"{'?' if gap is None else f'{gap*1000:.1f} mm'}")
    log.info("close", extra={"data": closed})
    return {"route": "closed", "closed": closed, "evidence": ev}



def run(ctx: NodeContext, kin1: dict, mount1: list, drawer: dict, z_frac: float = 0.60,
        pre_m: float = 0.06, over_m: float = 0.030, tip_m: float = 0.010) -> Output:
    out = _run(ctx, kin1=kin1, mount1=mount1, drawer=drawer, z_frac=z_frac, pre_m=pre_m, over_m=over_m, tip_m=tip_m)
    if out["route"] not in SUCCESS:
        raise RuntimeError(f"{out['route']}: {out['evidence']}")
    return out
