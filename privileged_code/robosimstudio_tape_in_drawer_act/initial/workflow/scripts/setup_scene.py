"""Survey: identify both arms' kinematics from the robot's own FK, then localize the tape (zed_left depth,
height above the local mat) and the open top drawer (right wrist depth from the start pose).

No arm moves here. Outputs are camera-derived estimates only.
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


class Output(TypedDict):
    route: str
    kin0: dict
    kin1: dict
    mount0: list
    mount1: list
    tape: dict
    drawer: dict
    evidence: str


def _mount(obs: dict, arm_id: int, cam: str) -> list:
    ee = tl.mat(obs["arms"][arm_id]["ee_pose"])
    return (np.linalg.inv(ee) @ tl.cam_matrix(tl.camera(obs, cam))).tolist()


def locate_tape(obs: dict, cam: str, center0=(0.35, -0.11), search_r: float = 0.13) -> dict:
    c = tl.camera(obs, cam)
    W, _, _ = tl.cloud(c, 1)
    W = W[np.linalg.norm(W[:, :2] - np.asarray(center0), axis=1) < search_r + 0.15]
    T, info = tl.level_correction(W, list(center0), 0.07, 0.20)
    Wc = tl.apply(T, W)
    d = np.linalg.norm(Wc[:, :2] - np.asarray(center0), axis=1)
    m = (d < search_r) & (Wc[:, 2] > 0.005) & (Wc[:, 2] < 0.045)
    P = Wc[m]
    if len(P) < 40:
        raise RuntimeError(f"tape: only {len(P)} points above the mat near {center0}")
    P = P[tl.largest_blob(P, 0.004)]
    ring = tl.ring_from_points(P[:, :2], P[:, :2].mean(0))
    # second pass with the local mat around the found ring
    T2, info2 = tl.level_correction(W, ring["center"], 0.07, 0.18)
    Wc = tl.apply(T2, W)
    d = np.linalg.norm(Wc[:, :2] - np.asarray(ring["center"]), axis=1)
    P = Wc[(d < 0.065) & (Wc[:, 2] > 0.005) & (Wc[:, 2] < 0.045)]
    P = P[tl.largest_blob(P, 0.004)]
    ring = tl.ring_from_points(P[:, :2], ring["center"])
    ring["top"] = float(np.percentile(P[:, 2], 97))
    ring["n_points"] = int(len(P))
    ring["mat"] = info2
    return ring


def run(ctx: NodeContext, drawer_look_target: Any = (0.46, -0.52, 0.09)) -> Output:
    tl._OFF.clear()
         # a new episode: no carried-over joint offsets from an earlier one in this process
    kin0 = tl.identify(ctx, 0)
    kin1 = tl.identify(ctx, 1)
    obs = ctx.tool("robot.get_observation")
    tl.dbg_save(obs, "setup")
    mount0 = _mount(obs, 0, "left_wrist")
    mount1 = _mount(obs, 1, "right_wrist")
    coarse = locate_tape(obs, "zed_left")
    # close looks: left wrist over the tape, right wrist high over the drawer area, both arms together
    C = np.array([coarse["center"][0], coarse["center"][1], 0.012])
    _, qL = tl.best_reach(kin0, tl.look_candidates(C, mount0), tl.joints(ctx, 0))
    _, qR = tl.best_reach(kin1, tl.look_candidates(drawer_look_target, mount1, dists=(0.42, 0.38, 0.46),
                                                   dirs=((-0.8, 0.0, 1.0), (-0.7, -0.2, 1.0), (-0.6, 0.15, 1.0),
                                                         (-1.0, 0.0, 1.0))),
                          tl.joints(ctx, 1))
    tl.move_joint(ctx, {0: qL, 1: qR}, max_vel=2.2)
    obs1 = tl.fresh_obs(ctx)
    tl.dbg_save(obs1, "survey_look")
    notes = []
    try:
        tape = tl.measure_tape(obs1, "left_wrist", coarse["center"])
        if not (0.040 < tape["r_out"] < 0.056 and np.linalg.norm(np.subtract(tape["center"], coarse["center"])) < 0.03):
            raise LookupError(f"close look disagrees (r_out {tape['r_out']:.3f})")
    except (LookupError, ValueError) as e:
        notes.append(f"close tape look failed ({e}); using the zed estimate")
        tape = dict(coarse, source="zed_left")
    drawer = None
    for o, cam in ((obs1, "right_wrist"), (obs, "right_wrist"), (obs, "zed_left")):
        try:
            W, _, _ = tl.cloud(tl.camera(o, cam), 1)
            drawer = tl.perceive_drawer(W)
            drawer["source"] = cam + ("" if o is obs1 else " (start pose)")
            break
        except (RuntimeError, ValueError, IndexError) as e:
            notes.append(f"drawer from {cam}: {e}")
    if drawer is None:
        raise RuntimeError("drawer not found: " + "; ".join(notes))
    sp = tl.sim_pose(ctx, "top_drawer")
    if sp is not None:
        drawer["sim_xy"] = sp[:2].tolist()            # to notice later whether the drawer was moved
    ev = (f"tape ({tape['source']}) centre {np.round(tape['center'], 4).tolist()} r_out {tape['r_out']*1000:.1f} mm "
          f"r_in {tape['r_in']*1000:.1f} mm top {tape.get('top', 0)*1000:.1f} mm; drawer ({drawer['source']}) yaw "
          f"{np.degrees(drawer['yaw']):.1f} deg opening {drawer['opening']*1000:.0f} mm floor "
          f"{drawer['z_floor']*1000:.0f} mm" + ("; " + "; ".join(notes) if notes else ""))
    log.info("setup", extra={"data": {"tape": tape, "drawer": drawer}})
    return {"route": "ok", "kin0": kin0, "kin1": kin1, "mount0": mount0, "mount1": mount1, "tape": tape,
            "drawer": drawer, "evidence": ev}
