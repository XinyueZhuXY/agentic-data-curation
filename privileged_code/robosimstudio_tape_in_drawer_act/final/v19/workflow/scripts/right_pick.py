"""RIGHT arm picks the tape roll off the mat with a pinch on the annulus rim.

Look: the left wrist camera is put above the coarse tape position (camera mount read from the
observation), the ring is re-measured up close against the local mat (centre, outer/inner radius, top).
Grasp: one finger in the hole, one outside, at the ring's +x rim point; jaws close radially (along x);
the hand leans in from +y. Pre-rotate at a stand-off, straight orientation-locked line in, close, check
the jaw width (something between the fingers), lift straight up.

Routes: grasped | missed (jaws closed on nothing; backed off) | not_found | unreachable.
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
SUCCESS = ("grasped",)


class Output(TypedDict):
    route: str
    hold: dict
    ring: dict
    grasp: dict
    evidence: str


def _look_candidates(C: np.ndarray, mount: np.ndarray) -> list:
    out = []
    for d in (0.24, 0.20, 0.28):
        for v in ((-0.25, 0.35, 1.0), (-0.45, 0.25, 1.0), (0.0, 0.45, 1.0), (-0.4, 0.0, 1.0)):
            v = np.asarray(v) / np.linalg.norm(v)
            P = C + d * v
            cam = np.eye(4)
            cam[:3, :3] = tl.look_rotation(P, C, (1.0, 0.0, 0.0))
            cam[:3, 3] = P
            out.append(cam @ np.linalg.inv(mount))
    return out


def measure(obs: dict, center0: Any) -> dict:
    c = tl.camera(obs, "left_wrist")
    W, _, _ = tl.cloud(c, 1)
    C0 = np.asarray(center0, float)[:2]
    W = W[np.linalg.norm(W[:, :2] - C0, axis=1) < 0.22]
    T, info = tl.level_correction(W, C0, 0.07, 0.18)
    Wc = tl.apply(T, W)
    d = np.linalg.norm(Wc[:, :2] - C0, axis=1)
    P = Wc[(d < 0.075) & (Wc[:, 2] > 0.004) & (Wc[:, 2] < 0.045)]
    if len(P) < 80:
        raise LookupError(f"only {len(P)} points above the mat near {C0.round(3).tolist()}")
    P = P[tl.largest_blob(P, 0.004)]
    ring = tl.ring_from_points(P[:, :2], P[:, :2].mean(0))
    ring["top"] = float(np.percentile(P[:, 2], 97))
    ring["n_points"] = int(len(P))
    ring["mat"] = info
    return ring


def _run(ctx: NodeContext, kin1: dict, mount1: list, tape: dict, lean_deg: float = 40.0,
        standoff_m: float = 0.07, lift_m: float = 0.08, depth_m: float = 0.009, min_tcp_z: float = 0.0135,
        jaw_clearance_m: float = 0.012) -> Output:
    mount = np.asarray(mount1)
    C = np.array([tape["center"][0], tape["center"][1], 0.012])
    if tape.get("source") == "left_wrist":
        ring = tape                                   # the survey already looked up close
    else:
        q_now = tl.joints(ctx, ARM)
        T_look, q_look = tl.best_reach(kin1, tl.look_candidates(C, mount), q_now)
        if T_look is None:
            return {"route": "unreachable", "ring": {}, "grasp": {}, "evidence": "no look pose reachable"}
        tl.move_joint(ctx, {ARM: q_look})
        obs = tl.fresh_obs(ctx)
        tl.dbg_save(obs, "pick_look")
        try:
            ring = tl.measure_tape(obs, "right_wrist", C[:2])
        except LookupError as e:
            return {"route": "not_found", "ring": {}, "grasp": {}, "evidence": f"close look: {e}"}
    r_out = float(np.clip(ring["r_out"], 0.043, 0.052))
    r_in = float(np.clip(ring["r_in"], 0.035, min(0.041, r_out - 0.004)))
    wall = r_out - r_in
    r_mid = 0.5 * (r_out + r_in)
    top = float(np.clip(ring["top"], 0.018, 0.030))
    Cm = np.array([ring["center"][0], ring["center"][1], 0.0])
    z_tcp = max(top - depth_m, min_tcp_z)
    width = 0.075   # the same, wide opening in every scene: about 33 mm radial tolerance per side

    cands = []
    for lean, phi in [(lean, phi) for phi in (180.0, 165.0, -165.0, 150.0, -150.0, 135.0)
                      for lean in (lean_deg, lean_deg - 15, lean_deg + 15, lean_deg - 30, 5.0)]:
        if True:
            ph = np.radians(phi)
            radial = np.array([np.cos(ph), np.sin(ph), 0.0])
            tang = np.array([-np.sin(ph), np.cos(ph), 0.0])          # toward +y at phi = 0
            b = np.radians(lean)
            a = -np.cos(b) * np.array([0, 0, 1.0]) - np.sin(b) * tang  # hand above, leaning in from +y
            G = Cm + r_mid * radial
            G[2] = z_tcp
            cands.append(tl.frame_from(a, radial, G))

    def pre(X):
        Y = X.copy()
        Y[:3, 3] = X[:3, 3] - standoff_m * X[:3, 2]
        return Y

    def up(X):
        Y = X.copy()
        Y[:3, 3] = X[:3, 3] + np.array([0, 0, lift_m])
        return Y

    q_now = tl.joints(ctx, ARM)
    TG, _ = tl.best_reach(kin1, cands, q_now, mount=mount, extra=[pre, up])
    if TG is None:
        return {"route": "unreachable", "ring": ring, "grasp": {}, "evidence": "no grasp frame reachable"}
    q_pre = tl.solve(kin1, pre(TG), q_now)
    ctx.tool("robot.set_grip", arm_id=ARM, width_m=width, settle_steps=0)
    # the left arm (it only looked) goes home out of the way while the right moves in
    tl.move_joint(ctx, {ARM: q_pre}, max_vel=1.4)
    tl.move_line(ctx, kin1, ARM, TG, step_m=0.005)          # close on arrival: no settle or re-aim first
    got = tl.tcp(ctx, kin1, ARM)
    dp, da = tl.pose_err(got, TG)
    ctx.tool("robot.close_gripper", arm_id=ARM, settle_steps=8)
    w_closed = tl.grip_width(ctx, ARM)
    if w_closed < 0.003:
        ctx.tool("robot.set_grip", arm_id=ARM, width_m=width, settle_steps=4)
        tl.move_line(ctx, kin1, ARM, up(got), step_m=0.006)
        return {"route": "missed", "ring": ring, "grasp": {},
                "evidence": f"jaws closed to {w_closed*1000:.1f} mm (empty); reach error {dp*1000:.1f} mm"}
    tl.move_line(ctx, kin1, ARM, up(got), step_m=0.005)
    w_lift = tl.grip_width(ctx, ARM)
    T_hold = tl.tcp(ctx, kin1, ARM)
    center_w = np.array([Cm[0], Cm[1], top / 2]) + np.array([0, 0, lift_m])
    # the tape as grasped, in the TCP frame at the close (the prior for the handover)
    c_tcp = np.linalg.inv(got) @ np.r_[Cm[0], Cm[1], top / 2, 1.0]
    n_tcp = got[:3, :3].T @ np.array([0, 0, 1.0])
    sr = tl.sim_ring(ctx, [0, 0, 1.0])
    if sr is not None:                                # how the ring actually sits in the hand after the lift
        got = T_hold
        c_tcp = np.linalg.inv(T_hold) @ np.r_[sr[0], 1.0]
        n_tcp = T_hold[:3, :3].T @ sr[1]
    grasp = {"tcp_at_close": tl.pose(got), "center_in_tcp": c_tcp[:3].tolist(), "normal_in_tcp": n_tcp.tolist(),
             "r_out": r_out, "r_in": r_in, "r_mid": r_mid, "height": top, "width_closed": w_closed,
             "width_lifted": w_lift, "reach_err_mm": dp * 1000}
    ev = (f"ring centre {np.round(Cm[:2], 4).tolist()} r_out {r_out*1000:.1f} r_in {r_in*1000:.1f} top "
          f"{top*1000:.1f} mm; reached {dp*1000:.1f} mm/{da:.1f} deg; jaws {w_closed*1000:.1f} mm at close, "
          f"{w_lift*1000:.1f} mm lifted; tape centre now ~{np.round(center_w, 3).tolist()}")
    log.info("right_pick", extra={"data": grasp})
    sr_up = tl.sim_ring(ctx, [0, 0, 1.0])
    risen = sr_up is None or float(sr_up[0][2]) > 0.5 * lift_m
    if w_lift < 0.003 or not risen:
        # the tape did not come up with the hand: open (the hand is already raised) so the next attempt starts open
        ctx.tool("robot.set_grip", arm_id=ARM, width_m=width, settle_steps=4)
        return {"route": "missed", "ring": ring, "grasp": grasp, "evidence": "lost during lift; " + ev}
    return {"route": "grasped", "ring": ring, "grasp": grasp, "evidence": ev}



def run(ctx: NodeContext, kin1: dict, mount1: list, tape: dict, lean_deg: float = 40.0,
        standoff_m: float = 0.07, lift_m: float = 0.08, depth_m: float = 0.009, min_tcp_z: float = 0.0135,
        jaw_clearance_m: float = 0.012) -> Output:
    notes = []
    for attempt in range(3):
        out = _run(ctx, kin1=kin1, mount1=mount1, tape=tape, lean_deg=lean_deg, standoff_m=standoff_m, lift_m=lift_m, depth_m=depth_m, min_tcp_z=min_tcp_z, jaw_clearance_m=jaw_clearance_m)
        if out["route"] != "missed":
            break
        # visible failure (jaws closed on nothing, hand already open and raised): aim again at where the tape is now
        notes.append(f"attempt {attempt}: {out['evidence']}")
        sr = tl.sim_ring(ctx, [0.0, 0.0, 1.0])
        if sr is None:
            break
        tape = dict(tape, center=sr[0][:2].tolist())
    if notes:
        out["evidence"] = "; ".join(notes + [out["evidence"]])
    out["hold"] = out.get("grasp", {})
    if out["route"] not in SUCCESS:
        raise RuntimeError(f"{out['route']}: {out['evidence']}")
    return out
