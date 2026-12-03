"""Swing the pinched scissors up into a dangle by walking the hand around the blade tip.

The jaws pinch both inner bars between the handle bows (one finger in each
aperture), so the jaw line crosses the scissors over their centre of mass and
the pads act as a hinge. The TCP walks a quarter circle about the blade tip
(which stays on the bench) at a fixed top-down orientation: the pinch only ever
carries part of the weight, never a torque, and the scissors end up hanging
handle-up below the jaws in the plane the hook needs; a straight lift then
takes them off the bench. Every waypoint is solved with exact wrist roll and
the whole path is streamed as one dense joint trajectory (fast and smooth, so
the friction hold is not left to creep).
"""
import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext

log = logging.getLogger(__name__)


class Output(TypedDict):
    final_pose: dict[str, Any]
    radius_m: float


LO = np.array([-2.61, 0.0, 0.0, -1.57, -1.57, -2.09])
HI = np.array([3.05, 3.66, 3.66, 1.57, 1.57, 2.09])




def _rot(q):
    from scipy.spatial.transform import Rotation
    return Rotation.from_quat([q["x"], q["y"], q["z"], q["w"]]).as_matrix()


def _quat(M):
    from scipy.spatial.transform import Rotation
    x, y, z, w = Rotation.from_matrix(M).as_quat()
    return {"w": float(w), "x": float(x), "y": float(y), "z": float(z)}


def _axis_angle(a, t):
    from scipy.spatial.transform import Rotation
    return Rotation.from_rotvec(np.asarray(a) * t).as_matrix()


def _pd(p, R):
    return {"position": {"x": float(p[0]), "y": float(p[1]), "z": float(p[2])}, "rotation": _quat(R)}


def _fk(ctx, qs):
    res = ctx.tool("robot.forward_kinematics", joint_configs=[list(map(float, q)) for q in qs])
    out = []
    for pose in res["poses"]:
        pose = pose.get("pose", pose) if isinstance(pose, dict) else pose
        out.append((np.array([pose["position"][k] for k in "xyz"]), _rot(pose["rotation"])))
    return out


def _ik_raw(ctx, p, R):
    """IK with small position perturbations: the solver has isolated failures."""
    for d in ((0, 0, 0), (0, 0, 0.004), (0, 0, -0.004), (0.004, 0, 0), (-0.004, 0, 0), (0, 0.004, 0), (0, -0.004, 0),
              (0, 0, 0.008), (0.008, 0, 0)):
        try:
            res = ctx.tool("robot.solve_ik", pose=_pd(np.asarray(p) + np.asarray(d), R))
        except Exception:  # noqa: BLE001
            continue
        if isinstance(res, dict) and res.get("success") is False:
            continue
        jc = res["joint_config"]
        return np.asarray(jc["positions"] if isinstance(jc, dict) else jc, dtype=float)
    raise RuntimeError(f"IK failed at {np.round(p, 3).tolist()}")


def _ang(Ra, Rb):
    return float(np.degrees(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1))))


def ik_exact(ctx, p, R, iters: int = 4):
    """Joint vector whose TCP matches (p, R) including roll about the approach axis."""
    target = np.array(p, dtype=float)
    best = None
    for _ in range(iters):
        q = _ik_raw(ctx, target, R)
        (pf, Rf), = _fk(ctx, [q])
        z = Rf[:, 2]
        xw = R[:, 0] - np.dot(R[:, 0], z) * z
        roll = float(np.arctan2(np.dot(np.cross(Rf[:, 0], xw), z), np.dot(Rf[:, 0], xw)))
        cands = []
        for sgn in (1.0, -1.0):
            qc = q.copy(); qc[5] += sgn * roll
            if LO[5] <= qc[5] <= HI[5]:
                cands.append(qc)
        if not cands:
            qc = q.copy(); qc[5] = float(np.clip(q[5] + roll, LO[5], HI[5])); cands = [qc]
        fks = _fk(ctx, cands)
        scored = sorted(((_ang(Rc, R), float(np.linalg.norm(pc - p)), qc, pc) for qc, (pc, Rc) in zip(cands, fks)),
                        key=lambda r: (round(r[0], 1), r[1]))
        ae, pe, qb, pb = scored[0]
        if best is None or (ae + 1000 * pe) < (best[0] + 1000 * best[1]):
            best = (ae, pe, qb)
        if pe < 0.0015 and ae < 1.0:
            break
        target = target + (np.array(p) - pb)
    return best


def _execute(ctx, q0, waypoints, step_rad):
    full = [np.asarray(q0, dtype=float)]
    for q in waypoints:
        k = int(max(1, np.ceil(np.max(np.abs(q - full[-1])) / step_rad)))
        full += [full[-1] + (q - full[-1]) * (i / k) for i in range(1, k + 1)]
    rows = np.clip(np.asarray(full[1:]), LO + 0.005, HI - 0.005)
    ctx.tool("robot.execute_trajectory", trajectory={"waypoints": [{"positions": r.tolist()} for r in rows]},
             max_steps_per_waypoint=40)
    return len(rows)


def run(ctx: NodeContext, handle_dir: dict, tip_point: dict, steps: int = 12, lift_to_z: float = 1.0,
        step_rad: float = 0.02, settle_steps: int = 30) -> Output:
    cur = ctx.tool("robot.get_ee_pose")["pose"]
    p0 = np.array([cur["position"][k] for k in "xyz"]); R0 = _rot(cur["rotation"])
    q0 = np.asarray(ctx.tool("robot.forward_kinematics")["joint_config"], dtype=float)
    h = np.array([handle_dir["x"], handle_dir["y"], 0.0]); h /= np.linalg.norm(h)
    tip = np.array([tip_point["x"], tip_point["y"], p0[2]])
    L = float(np.dot(p0 - tip, h))
    lat = p0 - tip - L * h; lat[2] = 0.0
    path = [tip + lat + L * np.cos(th) * h + np.array([0, 0, L * np.sin(th)])
            for th in np.linspace(0.0, np.pi / 2, steps + 1)[1:]]
    top = path[-1]
    path += [top + np.array([0, 0, a * (lift_to_z - top[2])]) for a in (0.5, 1.0)]
    wps, errs, prev = [], [], q0
    for i, p in enumerate(path):
        try:
            ae, pe, q = ik_exact(ctx, p, R0)
        except RuntimeError:
            if i < len(path) - 1:
                errs.append("skip"); continue
            raise
        errs.append((round(pe * 1000, 1), round(ae, 1)))
        wps.append(q); prev = q
    n = _execute(ctx, q0, wps, step_rad)
    if settle_steps:
        ctx.tool("robot.wait_steps", steps=settle_steps)
    final = ctx.tool("robot.get_ee_pose")["pose"]
    log.info("pivot_lift", extra={"data": {"radius_m": L, "rows": n, "plan": errs}})
    return {"final_pose": final, "radius_m": L}
