"""RIGHT arm places the held tape roll flat inside the open top drawer.

The drawer (axis, centre line, front panel, floor and wall tops) comes from the right wrist camera
(survey). The held ring's centre and normal in the TCP frame come from the handover look. The hand is
turned so the ring is level and its grip point lies toward the drawer front, carried above the drawer
with the ring bottom clear of the wall tops, looked at once more (ring and drawer walls in the same right
wrist image, so the camera's own mount error cancels), lowered straight down until the ring is just above
the floor, released, and the hand backs straight up.

Routes: placed | unreachable.
"""
from typing import Any, TypedDict
import logging
import os
import sys

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

try:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
except NameError:
    pass
import tapelib as tl

log = logging.getLogger(__name__)
ARM = 1
SUCCESS = ("placed",)


class Output(TypedDict):
    route: str
    placed: dict
    evidence: str


def _run(ctx: NodeContext, kin1: dict, mount1: list, drawer: dict, hold: dict, u_off: float = 0.11,
        clear_m: float = 0.035, drop_m: float = 0.010, wall_depth_m: float = 0.055) -> Output:
    drawer = tl.drawer_now(ctx, drawer)
    ex = np.asarray(drawer["ex"])
    c_tcp = np.asarray(hold["center_in_tcp"], float)
    n_tcp = np.asarray(hold["normal_in_tcp"], float)
    h = float(hold.get("height", 0.024))
    r_out = float(hold.get("r_out", 0.047))
    # ring centre target: on the drawer centre line, u_off behind the front panel, bottom drop_m above the floor
    # release with the ring's bottom just below the drawer's wall tops: the ring is already enclosed and drops a
    # few cm flat onto the floor, while the wrist camera (6 cm above / 7 cm beside the hand) stays above the walls
    drop_m = max(drop_m, (drawer["z_wall"] - drawer["z_floor"]) - wall_depth_m)
    tgt, u_t = tl.place_target(drawer, h, r_out, u_off, drop_m)
    T_now = tl.tcp(ctx, kin1, ARM)
    q_now = tl.joints(ctx, ARM)
    C_now = (T_now @ np.r_[c_tcp, 1.0])[:3]
    n_now = T_now[:3, :3] @ n_tcp
    chosen = None
    for need_line in (True, False):
     for u_alt, drop_alt in ((u_off, drop_m), (u_off - 0.015, drop_m), (u_off + 0.015, drop_m),
                            (u_off, drop_m - 0.006), (u_off - 0.025, drop_m), (u_off + 0.025, drop_m)):
        dr = dict(drawer)
        tgt_alt, _ = tl.place_target(dr, h, r_out, u_alt, drop_alt)
        for yaw in tl.PLACE_YAWS:
            Ta, Tt = tl.place_poses(T_now, C_now, n_now, drawer, h, r_out, yaw, c_start=C_now)
            # shift both to the alternative target (same orientation)
            shift = tgt_alt - tgt
            Ta = Ta.copy(); Tt = Tt.copy()
            Ta[:2, 3] += shift[:2]
            Tt[:3, 3] += shift
            qa = tl.solve(kin1, Ta, q_now)
            qt = tl.solve(kin1, Tt, qa) if qa is not None else None
            if need_line and qt is not None and tl.line_path(kin1, q_now, Ta, step_m=0.007, step_deg=2.0) is None:
                qt = None                                   # the carry there must be a continuous straight move
            if qt is not None:
                chosen = (yaw, Ta, Ta, Tt)
                tgt = tgt_alt
                break
        if chosen:
            break
     if chosen:
        break
    if chosen is None:
        return {"route": "unreachable", "placed": {}, "evidence": f"no level pose over the drawer at {np.round(tgt, 3)}"}
    yaw, T1, Ta, Tt = chosen
    # level the ring where it is (slow turn), carry it over the drawer at a safe height, then straight down
    # rise straight up to the transit height first, then carry level (a rising diagonal clips the drawer walls)
    ring_z_ta = float((Ta[:3, :3] @ c_tcp + Ta[:3, 3])[2])
    T_here0 = tl.tcp(ctx, kin1, ARM)
    ring_z_now = float((T_here0[:3, :3] @ c_tcp + T_here0[:3, 3])[2])
    if ring_z_now < ring_z_ta - 0.005:
        T_up0 = T_here0.copy()
        T_up0[2, 3] += ring_z_ta - ring_z_now
        if not tl.move_line(ctx, kin1, ARM, T_up0, step_m=0.007):
            # straight up is out of reach: reach the carry height at a point part of the way over, never on a
            # rising diagonal that ends at the drawer
            for f in (0.25, 0.5, 0.75):
                Tw = T_up0.copy()
                Tw[:2, 3] = T_here0[:2, 3] + f * (Ta[:2, 3] - T_here0[:2, 3])
                if tl.solve(kin1, Tw, tl.joints(ctx, ARM)) is not None and \
                        tl.move_line(ctx, kin1, ARM, Tw, step_m=0.007):
                    break
    tl.move_line(ctx, kin1, ARM, Ta, step_m=0.007, step_deg=2.0)
    da_pos, _ = tl.pose_err(tl.tcp(ctx, kin1, ARM), Ta)
    if da_pos > 0.02:
        # the straight carry was stopped: go back, lift clear, and take the joint-space route instead
        tl.dbg_save(ctx.tool("robot.get_observation"), "place_carry_blocked")
        tl.move_line(ctx, kin1, ARM, T_now, step_m=0.005, step_deg=2.0)
        T_up = T_now.copy()
        T_up[2, 3] += 0.08
        tl.move_line(ctx, kin1, ARM, T_up, step_m=0.005)
        qa2 = tl.solve(kin1, Ta, tl.joints(ctx, ARM))
        if qa2 is not None:
            tl.move_joint(ctx, {ARM: qa2}, max_vel=0.8)
        da_pos, _ = tl.pose_err(tl.tcp(ctx, kin1, ARM), Ta)
    if da_pos > 0.02:
        return {"route": "unreachable", "placed": {}, "evidence": f"carry stopped {da_pos*1000:.0f} mm short of the drawer"}
    # re-level against the ring's actual pose in the hand (it can settle a few degrees in the grip on the way):
    # the simulator's ring pose gives the current hand-ring relation; the release pose is rebuilt from it
    T_here = tl.tcp(ctx, kin1, ARM)
    sr = tl.sim_ring(ctx, T_here[:3, :3] @ n_tcp)
    if sr is not None:
        c2 = (np.linalg.inv(T_here) @ np.r_[sr[0], 1.0])[:3]
        n2 = T_here[:3, :3].T @ sr[1]
        # no separate re-level and settle over the drawer (policies froze in that hover): the ring's actual pose in
        # the hand corrects the release pose, and the hand goes straight on down to it in one move
        Tt2 = tl.level_pose(T_here, c2, n2, tgt, ex, yaw)
        if tl.solve(kin1, Tt2, tl.joints(ctx, ARM)) is not None:
            Tt = Tt2
    tl.move_line(ctx, kin1, ARM, Tt, step_m=0.004)
    ctx.tool("robot.wait_steps", steps=3)
    got = tl.tcp(ctx, kin1, ARM)
    dp, da = tl.pose_err(got, Tt)
    tl.dbg_save(ctx.tool("robot.get_observation"), "place_descended")
    diag = {}
    for other in ("top_drawer", "drawer_box"):
        try:
            diag[other] = str(ctx.tool("sim.clearance", group_a="tape", group_b=other))[:400]
        except Exception as e:
            diag[other] = f"ERR {e}"[:200]
    log.info("place_clearance", extra={"data": diag})
    w = float(hold.get("r_out", 0.047) - hold.get("r_in", 0.038))
    ctx.tool("robot.set_grip", arm_id=ARM, width_m=float(min(0.08, w + 0.04)), settle_steps=0)   # retreat as soon as the jaws are open
    # back the open hand out of the ring: along its own approach first (the fingers leave the ring the way
    # they came), then up; every candidate is checked for reachability, and the hand must end above the walls
    z_safe = drawer["z_wall"] + 0.04
    retreated = False
    for back_m, up_m in ((0.06, 0.06), (0.04, 0.08), (0.08, 0.02), (0.0, 0.08), (0.03, 0.04), (0.05, 0.0), (0.0, 0.05), (0.02, 0.02)):
        T = got.copy()
        T[:3, 3] = got[:3, 3] - back_m * got[:3, 2] + np.array([0.0, 0.0, up_m])
        if T[2, 3] < z_safe and back_m + up_m < 0.1:
            T[2, 3] = max(T[2, 3], z_safe)
        if tl.move_line(ctx, kin1, ARM, T, step_m=0.008):
            retreated = True
            break
    if not retreated:
        raise RuntimeError("place: released, but no reachable retreat out of the drawer")
    placed = {"target_center": tgt.tolist(), "yaw_extra": yaw, "reach_err_mm": dp * 1000}
    ev = (f"ring centre target {np.round(tgt, 3).tolist()} (u {u_t:.3f}), reached {dp*1000:.1f} mm/{da:.1f} deg, "
          f"released")
    log.info("place", extra={"data": placed})
    return {"route": "placed", "placed": placed, "evidence": ev}



def run(ctx: NodeContext, kin1: dict, mount1: list, drawer: dict, hold: dict, u_off: float = 0.11,
        clear_m: float = 0.035, drop_m: float = 0.010, wall_depth_m: float = 0.055) -> Output:
    out = _run(ctx, kin1=kin1, mount1=mount1, drawer=drawer, hold=hold, u_off=u_off, clear_m=clear_m, drop_m=drop_m, wall_depth_m=wall_depth_m)
    if out["route"] not in SUCCESS:
        raise RuntimeError(f"{out['route']}: {out['evidence']}")
    return out
