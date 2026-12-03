"""Hanging poses for scissors that dangle from a pinch on one bow's rim.

The pinch is a hinge about the jaw line, so after the swing-up the scissors
hang handle-up in the plane of the jaw line whatever the hand's pitch. The free
bow's centre is therefore fixed relative to the jaw contact: the grasp-time
offset (both from the overhead RGB-D perception) turned a quarter turn about
the jaw line. The hand is pitched about the jaw line just enough that the
gripper body stands back from the pegboard, and the free bow is brought onto
the line of the perceived shank: in front of the tip, across it, then lowered
so its rim bears on the shank.
"""
import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext

log = logging.getLogger(__name__)

#: TCP-to-flange offset of this hand in the TCP frame (robot.describe_arm tcp_offset, tcp_rotation).
FLANGE_IN_TCP = np.array([-0.044, 0.0, -0.13])


class Output(TypedDict):
    pre_pose: dict[str, Any]
    insert_pose: dict[str, Any]
    lower_pose: dict[str, Any]
    retreat_pose: dict[str, Any]
    pitch_deg: float
    bow_rel: dict[str, float]
    jaw_axis: dict[str, float]
    contact_depth_m: float


def _R(q):
    from scipy.spatial.transform import Rotation
    return Rotation.from_quat([q["x"], q["y"], q["z"], q["w"]]).as_matrix()


def _q(M):
    from scipy.spatial.transform import Rotation
    x, y, z, w = Rotation.from_matrix(M).as_quat()
    return {"w": float(w), "x": float(x), "y": float(y), "z": float(z)}


def _aa(a, t):
    from scipy.spatial.transform import Rotation
    return Rotation.from_rotvec(np.asarray(a) * t).as_matrix()


def _v(d):
    return np.array([float(d["x"]), float(d["y"]), float(d["z"])])


def _pose(p, R):
    return {"position": {"x": float(p[0]), "y": float(p[1]), "z": float(p[2])}, "rotation": _q(R)}


LO = np.array([-2.61, 0.0, 0.0, -1.57, -1.57, -2.09])
HI = np.array([3.05, 3.66, 3.66, 1.57, 1.57, 2.09])




def _axis_angle(a, t):
    from scipy.spatial.transform import Rotation
    return Rotation.from_rotvec(np.asarray(a) * t).as_matrix()


def _pd(p, R):
    return {"position": {"x": float(p[0]), "y": float(p[1]), "z": float(p[2])}, "rotation": _q(R)}


def _fk(ctx, qs):
    res = ctx.tool("robot.forward_kinematics", joint_configs=[list(map(float, q)) for q in qs])
    out = []
    for pose in res["poses"]:
        pose = pose.get("pose", pose) if isinstance(pose, dict) else pose
        out.append((np.array([pose["position"][k] for k in "xyz"]), _R(pose["rotation"])))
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



def run(ctx: NodeContext, ee_pose_at_grasp: dict, bow_a: dict, bow_b: dict, bow_index: int, handle_dir: dict,
        table_z: float, shaft_tip: dict, fixture_axis: dict, bar_mid_m: float = 0.007, shank_drop_m: float = 0.003,
        pre_m: float = 0.06, insert_m: float = 0.016, lower_m: float = 0.012, bow_lift_m: float = 0.003,
        housing_clear_m: float = 0.03, retreat_m: float = 0.08,
        shank_lateral_m: float = 0.0045) -> Output:
    Rg = _R(ee_pose_at_grasp["rotation"]); pg = _v(ee_pose_at_grasp["position"])
    a0 = Rg[:, 2]
    d_c = float((pg[2] - (float(table_z) + bar_mid_m)) / max(1e-6, -a0[2]))
    c0 = pg + d_c * a0                                      # jaw contact centre on the gripped rim
    h = _v(handle_dir); h[2] = 0.0; h /= np.linalg.norm(h)
    swing = _aa(np.cross(h, [0, 0, 1.0]) / np.linalg.norm(np.cross(h, [0, 0, 1.0])), np.pi / 2)
    jaw = Rg[:, 1] / np.linalg.norm(Rg[:, 1])               # this hand closes along TCP y
    u = _v(fixture_axis); u[2] = 0.0; u /= np.linalg.norm(u)
    tip = _v(shaft_tip); shank_z = float(shaft_tip["z"]) - shank_drop_m
    tried = []
    choice = None
    for bi in (int(bow_index), 1 - int(bow_index)):
        free = _v([bow_a, bow_b][bi]); free[2] = float(table_z) + bar_mid_m
        other = _v([bow_a, bow_b][1 - bi]); other[2] = free[2]
        outward = free - other; outward[2] = 0.0; outward /= np.linalg.norm(outward)
        # a finger sits in the inner part of the aperture: aim the shank at its free outer strip
        rel = swing @ (free + shank_lateral_m * outward - c0)
        for deg in sorted(range(-70, 71, 5), key=lambda d: (abs(d), d)):
            Rp = _aa(jaw, np.radians(deg)) @ Rg
            if not ((Rp @ FLANGE_IN_TCP)[0] <= -housing_clear_m and Rp[2, 2] < -0.2):
                continue
            a = Rp[:, 2]

            def tcp(s, dz):
                target = tip - s * u; target[2] = shank_z + dz
                return target - rel - d_c * a

            poses = [tcp(-pre_m, bow_lift_m), tcp(insert_m, bow_lift_m), tcp(insert_m, bow_lift_m - lower_m)]
            ok = True
            errs = []
            for pp in poses:
                try:
                    ae, pe, _ = ik_exact(ctx, pp, Rp)
                except RuntimeError:
                    ok = False; break
                errs.append((round(pe * 1000, 1), round(ae, 1)))
                if pe > 0.002 or ae > 2.0:
                    ok = False; break
            tried.append((bi, deg, ok, errs))
            if ok:
                choice = (bi, deg, Rp, poses, rel); break
        if choice:
            break
    if choice is None:
        raise RuntimeError(f"no reachable hanging approach: {tried}")
    bi, deg, Rp, (pre, ins, low), rel_c = choice
    ret = low + retreat_m * u + np.array([0, 0, 0.03])
    out = {"pre_pose": _pose(pre, Rp), "insert_pose": _pose(ins, Rp), "lower_pose": _pose(low, Rp),
           "retreat_pose": _pose(ret, Rp), "pitch_deg": float(deg),
           "bow_rel": {"x": float(rel_c[0]), "y": float(rel_c[1]), "z": float(rel_c[2])},
           "jaw_axis": {"x": float(jaw[0]), "y": float(jaw[1]), "z": float(jaw[2])}, "contact_depth_m": d_c}
    log.info("hang", extra={"data": {**out, "bow": bi, "tried": tried, "d_c": d_c}})
    return out
