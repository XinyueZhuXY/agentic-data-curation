"""Move the TCP to a pose, confirm the arrival with robot.get_ee_pose, and fix wrist roll.

A planner report is not an arrival: after the move the live TCP is read back; a
position miss gets one straight-line Cartesian correction. This arm's IK does
not honour roll about the tool axis, so a residual roll is measured and removed
by turning the last (wrist-roll) joint by that angle, verified by re-reading the
TCP. ``roll_symmetric`` treats the jaw's closing axis as sign-free (a parallel
jaw on a free object), otherwise the full roll is enforced (object in hand).
"""
import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext

log = logging.getLogger(__name__)


class Output(TypedDict):
    final_pose: dict[str, Any]
    position_error_m: float
    angle_error_deg: float


def _rot(q):
    from scipy.spatial.transform import Rotation
    return Rotation.from_quat([q["x"], q["y"], q["z"], q["w"]]).as_matrix()


def _err(actual, wanted, symmetric):
    pa = np.array([actual["position"][k] for k in "xyz"]); pw = np.array([wanted["position"][k] for k in "xyz"])
    Ra = _rot(actual["rotation"]); Rw = _rot(wanted["rotation"])
    za, zw = Ra[:, 2], Rw[:, 2]
    tilt = float(np.degrees(np.arccos(np.clip(np.dot(za, zw), -1, 1))))
    # roll: signed angle from actual x to wanted x about the actual approach axis
    xw = Rw[:, 0] - np.dot(Rw[:, 0], za) * za
    xa = Ra[:, 0]
    roll = float(np.degrees(np.arctan2(np.dot(np.cross(xa, xw), za), np.dot(xa, xw))))
    if symmetric:
        roll = (roll + 90.0) % 180.0 - 90.0
    return float(np.linalg.norm(pa - pw)), tilt, roll


def _joints(ctx):
    obs = ctx.tool("robot.get_observation")
    return [float(v) for v in obs["arms"][0]["joint_state"]["positions"]]


def _ik(ctx, pose):
    res = ctx.tool("robot.solve_ik", pose=pose)
    if isinstance(res, dict) and res.get("success") is False:
        raise RuntimeError(f"IK failed for {pose['position']}: {str(res)[:200]}")
    jc = res["joint_config"]
    return np.asarray(jc["positions"] if isinstance(jc, dict) else jc, dtype=float)


def _slow(ctx, wanted, mode, step_m, step_rad):
    """Execute a dense joint trajectory so a friction-held object is not shaken loose."""
    from scipy.spatial.transform import Rotation, Slerp
    cur = ctx.tool("robot.get_ee_pose")["pose"]
    q0 = np.asarray(_joints(ctx), dtype=float)
    # the IK solver re-picks wrist roll; carry the live wrist's offset from it
    off5 = q0[5] - _ik(ctx, cur)[5]
    if mode == "slow_line":
        p0 = np.array([cur["position"][k] for k in "xyz"]); p1 = np.array([wanted["position"][k] for k in "xyz"])
        r0, r1 = (_rot(cur["rotation"]), _rot(wanted["rotation"]))
        ang = Rotation.from_matrix(r0.T @ r1).magnitude()
        n = int(max(2, np.ceil(np.linalg.norm(p1 - p0) / step_m), np.ceil(ang / step_rad)))
        sl = Slerp([0, 1], Rotation.from_matrix([r0, r1]))
        rows = []
        for a in np.linspace(0, 1, n + 1)[1:]:
            x, y, z, w = sl([a]).as_quat()[0]
            p = p0 + a * (p1 - p0)
            q = _ik(ctx, {"position": {"x": p[0], "y": p[1], "z": p[2]}, "rotation": {"w": w, "x": x, "y": y, "z": z}})
            q[5] += off5
            rows.append(q)
        rows = np.asarray(rows)
        # refine density in joint space too
        full = [q0]
        for q in rows:
            k = int(max(1, np.ceil(np.max(np.abs(q - full[-1])) / step_rad)))
            full += [full[-1] + (q - full[-1]) * (i / k) for i in range(1, k + 1)]
        rows = np.asarray(full[1:])
    else:
        q1 = _ik(ctx, wanted)
        q1[5] += off5
        k = int(max(2, np.ceil(np.max(np.abs(q1 - q0)) / step_rad)))
        rows = np.asarray([q0 + (q1 - q0) * (i / k) for i in range(1, k + 1)])
    lo = np.array([-2.61, 0.0, 0.0, -1.57, -1.57, -2.09]); hi = np.array([3.05, 3.66, 3.66, 1.57, 1.57, 2.09])
    rows = np.clip(rows, lo + 0.01, hi - 0.01)
    ctx.tool("robot.execute_trajectory", trajectory={"waypoints": [{"positions": r.tolist()} for r in rows]},
             max_steps_per_waypoint=40)
    return len(rows)


def run(ctx: NodeContext, pose: dict, mode: str = "joint", tolerance_m: float = 0.008,
        tolerance_deg: float = 6.0, roll_symmetric: bool = False, fix_roll: bool = True,
        step_m: float = 0.004, step_rad: float = 0.02) -> Output:
    wanted = {"position": dict(pose["position"]), "rotation": dict(pose["rotation"])}
    nwp = 0
    if mode == "cartesian_legs":
        # Short straight legs holding the live wrist: the Cartesian servo keeps the
        # full orientation, so a friction-held object is neither twisted nor jerked.
        from scipy.spatial.transform import Rotation, Slerp
        cur = ctx.tool("robot.get_ee_pose")["pose"]
        _, ct, cr = _err(cur, wanted, roll_symmetric)
        r_end = cur["rotation"] if (ct < 3.0 and abs(cr) < 3.0) else wanted["rotation"]
        r0, r1 = _rot(cur["rotation"]), _rot(r_end)
        ang = Rotation.from_matrix(r0.T @ r1).magnitude()
        sl = Slerp([0, 1], Rotation.from_matrix([r0, r1]))
        p0 = np.array([cur["position"][k] for k in "xyz"]); p1 = np.array([wanted["position"][k] for k in "xyz"])
        nwp = int(max(1, np.ceil(np.linalg.norm(p1 - p0) / step_m), np.ceil(ang / step_rad)))
        for i in range(1, nwp + 1):
            p = p0 + (p1 - p0) * (i / nwp)
            x, y, z, w = sl([i / nwp]).as_quat()[0]
            ctx.tool("robot.go_to_pose_cartesian", pose={"position": {"x": p[0], "y": p[1], "z": p[2]},
                                                         "rotation": {"w": w, "x": x, "y": y, "z": z}})
    elif mode.startswith("slow"):
        nwp = _slow(ctx, wanted, mode, step_m, step_rad)
    elif mode == "cartesian":
        # Hold the wrist we already corrected: the IK would otherwise re-pick a roll.
        cur = ctx.tool("robot.get_ee_pose")["pose"]
        _, ct, cr = _err(cur, wanted, roll_symmetric)
        rot = dict(cur["rotation"]) if (ct < 3.0 and abs(cr) < 3.0) else dict(wanted["rotation"])
        ctx.tool("robot.go_to_pose_cartesian", pose={"position": dict(wanted["position"]), "rotation": rot})
    else:
        ctx.tool("robot.go_to_pose", pose=wanted)
    actual = ctx.tool("robot.get_ee_pose")["pose"]
    pe, tilt, roll = _err(actual, wanted, roll_symmetric)
    hist = [(round(pe * 1000, 1), round(tilt, 1), round(roll, 1), nwp)]
    if pe > tolerance_m:
        ctx.tool("robot.go_to_pose_cartesian", pose=wanted)
        actual = ctx.tool("robot.get_ee_pose")["pose"]
        pe, tilt, roll = _err(actual, wanted, roll_symmetric)
        hist.append((round(pe * 1000, 1), round(tilt, 1), round(roll, 1)))
    sign = 1.0
    for _ in range(3):
        if not fix_roll or abs(roll) <= 1.5:
            break
        q = _joints(ctx)
        q5 = q[5] + sign * np.radians(roll)
        if abs(q5) > 2.05:
            q5 = q[5] - sign * np.radians(roll)  # the other way round is the only one inside the stop
        q[5] = float(np.clip(q5, -2.05, 2.05))
        ctx.tool("robot.move_to_joints", joint_config=q)
        actual = ctx.tool("robot.get_ee_pose")["pose"]
        prev = roll
        pe, tilt, roll = _err(actual, wanted, roll_symmetric)
        hist.append((round(pe * 1000, 1), round(tilt, 1), round(roll, 1)))
        if abs(roll) > abs(prev):
            sign = -sign
        if pe > 0.5 * tolerance_m:
            # turning the wrist swings the TCP about the joint axis: translate back, keeping this wrist
            ctx.tool("robot.go_to_pose_cartesian",
                     pose={"position": dict(wanted["position"]), "rotation": dict(actual["rotation"])})
            actual = ctx.tool("robot.get_ee_pose")["pose"]
            pe, tilt, roll = _err(actual, wanted, roll_symmetric)
            hist.append((round(pe * 1000, 1), round(tilt, 1), round(roll, 1)))
    log.info("arrival", extra={"data": {"mode": mode, "history_mm_tilt_roll": hist}})
    if pe > tolerance_m or tilt > tolerance_deg or abs(roll) > tolerance_deg:
        raise RuntimeError(f"{mode} move missed: {pe * 1000:.1f} mm, tilt {tilt:.1f} deg, roll {roll:.1f} deg; history {hist}")
    return {"final_pose": actual, "position_error_m": pe, "angle_error_deg": max(tilt, abs(roll))}
