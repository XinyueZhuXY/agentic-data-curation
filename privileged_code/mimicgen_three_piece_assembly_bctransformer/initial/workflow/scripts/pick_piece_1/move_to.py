"""Servo the TCP to a pose and verify arrival from the live TCP pose.

`cartesian=True` uses robot.go_to_pose_cartesian (straight line).  A contact
stall is an expected outcome on a descent; `require_tol_m` <= 0 skips the
arrival check.

`carrot_m` > 0 makes the move velocity-limited: the goal handed to the servo
advances along the straight line `carrot_m` ahead of the hand, a couple of
ticks at a time, ramping up over the first segments.  A saturated jump from
rest swings a part hanging from a narrow ridge/cube grip about the finger
pad axis (measured 20-90 deg cants in dev/final traces); a steady carrot
keeps the acceleration low without making the carry slower than the
servo's own slow convergence tail.
"""
import logging
import math
from typing import TypedDict

from gap import NodeContext

logger = logging.getLogger(__name__)


class Output(TypedDict):
    final_pose: dict
    position_error_m: float


def _go(ctx, pose, tol, n):
    kw = {}
    if tol > 0:
        kw["tolerance"] = float(tol)
    if n > 0:
        kw["max_steps"] = int(n)
    try:
        return ctx.tool("robot.go_to_pose", pose=pose, **kw)
    except Exception as exc:  # noqa: BLE001 - a stall is an expected outcome; verified below
        logger.warning("move_to stalled", extra={"data": {"stalled": str(exc)[:600]}})
        return {"stalled": str(exc)[:600]}



def _fast_servo(ctx, pose, tol, max_steps, grip, gain=1.6, ki=0.25, rot_gain=1.2, rot_tol=0.03):
    """PI servo on the live TCP pose through the env controller.

    The connector's go_to_pose leaves a 5-10 mm steady-state offset and a
    long convergence tail (and treats small rotation errors as unconverged),
    which costs tens of control steps per leg.  This loop commands the
    normalized OSC_POSE delta directly (0.05 m / 0.5 rad per unit action),
    with an integral term on position, and stops on tolerance.
    """
    import numpy as np
    from scipy.spatial.transform import Rotation as R
    q = pose["rotation"]
    Rg = R.from_quat([q["x"], q["y"], q["z"], q["w"]])
    g = np.array([float(pose["position"][k]) for k in "xyz"])
    integ = np.zeros(3)
    n = 0
    err = 1.0
    for n in range(1, int(max_steps) + 1):
        ee = ctx.tool("robot.get_ee_pose")["pose"]
        p = np.array([float(ee["position"][k]) for k in "xyz"])
        qc = ee["rotation"]
        Rc = R.from_quat([qc["x"], qc["y"], qc["z"], qc["w"]])
        e = g - p
        rv = (Rg * Rc.inv()).as_rotvec()
        err = float(np.linalg.norm(e))
        if err < tol and float(np.linalg.norm(rv)) < rot_tol:
            break
        integ = np.clip(integ + ki * e / 0.05, -0.4, 0.4)
        a = np.clip(gain * e / 0.05 + integ, -1.0, 1.0)
        ar = np.clip(rot_gain * rv / 0.5, -1.0, 1.0)
        ctx.tool("sim.apply_policy_action", action=[float(a[0]), float(a[1]), float(a[2]),
                                                     float(ar[0]), float(ar[1]), float(ar[2]), float(grip)])
    return {"servo_steps": n, "err_m": err}

def run(ctx: NodeContext, pose: dict, cartesian: bool = False, tolerance: float = 0.0,
        max_steps: int = 80, require_tol_m: float = 0.0, carrot_m: float = 0.0,
        carrot_ticks: int = 2, fast: bool = False, grip: float = -1.0,
        distance_m: float = -1.0, skip_below_m: float = 0.0, move_m: dict | None = None,
        skip_z_m: float = 0.006) -> Output:
    res = None
    if skip_below_m > 0 and move_m:
        # xy-only test: the hover height need not be millimetre-exact
        dxy = math.hypot(float(move_m.get("x", 1.0)), float(move_m.get("y", 1.0)))
        distance_m = dxy if abs(float(move_m.get("z", 1.0))) < skip_z_m else 1.0
    if skip_below_m > 0 and 0.0 <= distance_m < skip_below_m:
        # the part is already on target (mate_feature's live distance): a
        # tight-tolerance servo here only grinds against the OSC offset
        actual = ctx.tool("robot.get_ee_pose")["pose"]
        return {"final_pose": actual, "position_error_m": 0.0}
    if carrot_m > 0 and not cartesian:
        start = ctx.tool("robot.get_ee_pose")["pose"]["position"]
        p0 = [float(start[k]) for k in "xyz"]
        p1 = [float(pose["position"][k]) for k in "xyz"]
        dist = math.sqrt(sum((p1[i] - p0[i]) ** 2 for i in range(3)))
        if dist > 2 * carrot_m:
            u = [(p1[i] - p0[i]) / dist for i in range(3)]
            s = 0.0
            k = 0
            while s < dist - carrot_m:
                k += 1
                ramp = min(1.0, 0.35 * k)
                s = min(dist - carrot_m, s + carrot_m * ramp)
                cur = ctx.tool("robot.get_ee_pose")["pose"]["position"]
                # project progress from the live hand so the carrot never runs away
                prog = sum((float(cur["xyz"[i]]) - p0[i]) * u[i] for i in range(3))
                s = min(s, prog + carrot_m * 1.5)
                g = [p0[i] + u[i] * (s + carrot_m * ramp) for i in range(3)]
                _go(ctx, {"position": {"x": g[0], "y": g[1], "z": g[2]}, "rotation": pose["rotation"]},
                    0.0, carrot_ticks)
                if k > 80:
                    break
    if cartesian:
        try:
            res = ctx.tool("robot.go_to_pose_cartesian", pose=pose)
        except Exception as exc:  # noqa: BLE001
            res = {"stalled": str(exc)[:600]}
            logger.warning("move_to stalled", extra={"data": res})
    elif fast:
        res = _fast_servo(ctx, pose, max(tolerance, 0.002), max_steps, grip)
    else:
        res = _go(ctx, pose, tolerance, max_steps)
    actual = ctx.tool("robot.get_ee_pose")["pose"]
    err = math.sqrt(sum((actual["position"][k] - pose["position"][k]) ** 2 for k in "xyz"))
    logger.info("move_to", extra={"data": {"err_m": err, "result": res}})
    if require_tol_m > 0 and err > require_tol_m:
        raise RuntimeError(f"move_to arrival error {err*1000:.1f} mm > {require_tol_m*1000:.1f} mm")
    return {"final_pose": actual, "position_error_m": float(err)}
