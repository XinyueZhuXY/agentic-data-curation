"""Stand the pinched scissors up about their blade tip, then lift them caged on a finger.

The jaws pinch the outer rim of one handle bow with one finger through its
aperture. The hand then turns rigidly with the scissors about the blade tip,
which stays on the bench as a hinge (handle end rising, the hand turning from
pointing down to pointing along the handle direction), so the bench carries
part of the weight while the hold is still friction-only. After the quarter
turn the inner finger passes horizontally through the bow and the scissors are
caged on it; only then do they leave the bench with a straight lift.

The arm's IK does not honour wrist roll, so every waypoint is solved exactly:
IK for the approach direction and position, forward kinematics to read the
residual roll, the wrist-roll joint turned by it, and the position target
shifted to cancel the swing of the off-axis TCP; then the waypoints are
streamed as one dense joint trajectory.
"""
import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext

log = logging.getLogger(__name__)

LO = np.array([-2.61, 0.0, 0.0, -1.57, -1.57, -2.09])
HI = np.array([3.05, 3.66, 3.66, 1.57, 1.57, 2.09])


class Output(TypedDict):
    final_pose: dict[str, Any]
    position_error_m: float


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


def run(ctx: NodeContext, handle_dir: dict, tip_point: dict, table_z: float, hinge_height_m: float = 0.002,
        steps: int = 14, lift_m: float = 0.10, step_rad: float = 0.02,
        hinge_deg: float = 70.0, finish_steps: int = 5) -> Output:
    cur = ctx.tool("robot.get_ee_pose")["pose"]
    p0 = np.array([cur["position"][k] for k in "xyz"]); R0 = _rot(cur["rotation"])
    q0 = np.asarray(ctx.tool("robot.forward_kinematics")["joint_config"], dtype=float)
    h = np.array([handle_dir["x"], handle_dir["y"], 0.0]); h /= np.linalg.norm(h)
    axis = np.cross(h, [0.0, 0.0, 1.0]); axis /= np.linalg.norm(axis)
    hinge = np.array([tip_point["x"], tip_point["y"], float(table_z) + hinge_height_m])
    wps, errs = [], []
    prev = q0
    th_h = np.radians(hinge_deg)
    path = []
    for th in np.linspace(0.0, th_h, steps + 1)[1:]:  # on the hinge, tip on the bench
        Rt = _axis_angle(axis, th)
        path.append((th, hinge + Rt @ (p0 - hinge), Rt @ R0))
    for a in np.linspace(0.0, 1.0, finish_steps + 1)[1:]:  # finish the turn while rising off the bench
        th = th_h + a * (np.pi / 2 - th_h)
        Rt = _axis_angle(axis, th)
        path.append((th, hinge + Rt @ (p0 - hinge) + np.array([0, 0, a * lift_m]), Rt @ R0))
    Rf = path[-1][2]; pf = path[-1][1]
    for idx, (th, p, Rm) in enumerate(path):
        try:
            ae, pe, q = ik_exact(ctx, p, Rm)
        except RuntimeError:
            if idx < len(path) - 1:
                errs.append(("skip", round(float(np.degrees(th)))))
                continue
            raise
        jump = float(np.max(np.abs(q - prev)))
        errs.append((round(pe * 1000, 1), round(ae, 1), round(jump, 2)))
        if jump > 0.8:
            raise RuntimeError(f"IK branch jump of {jump:.2f} rad at {np.degrees(th):.0f} deg of the turn")
        wps.append(q); prev = q
    n = _execute(ctx, q0, wps, step_rad)
    actual = ctx.tool("robot.get_ee_pose")["pose"]
    perr = float(np.linalg.norm(np.array([actual["position"][k] for k in "xyz"]) - pf))
    aerr = _ang(_rot(actual["rotation"]), Rf)
    log.info("tilt_lift", extra={"data": {"hinge": hinge.round(4).tolist(), "radius_m": float(np.linalg.norm(p0 - hinge)),
                                          "plan_mm_deg_jump": errs, "rows": n, "pos_err_m": perr, "ang_err_deg": aerr}})
    if perr > 0.02 or aerr > 6.0:
        raise RuntimeError(f"tilt-lift ended {perr * 1000:.0f} mm / {aerr:.1f} deg from its target")
    return {"final_pose": actual, "position_error_m": perr}
