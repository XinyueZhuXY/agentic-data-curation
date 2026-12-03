"""Level the held part and align its yaw to the mating body, by re-orienting
the hand before the final mate rounds.

* Cant: the part can sit a few degrees canted in the jaws.  A canted piece_2
  wedges in its 3 mm-clearance slot and seats 1-2 mm high, outside the native
  z tolerance (dev seeds 8200067/138/159).
* Yaw: piece_1's ridge (0.034 x 0.102 m) must enter piece_2's 0.040 m slot,
  which tolerates only ~3.4 deg of relative yaw; a part that yawed during a
  relocation drop or a grasp jams on the ridge top and knocks piece_1 out of
  the base (dev seed 8200044).  Yaw error is taken modulo the mating
  symmetry (180 deg ridge/slot, 90 deg square hole).

go_to_pose treats a 2-3 deg orientation error as converged, so the
correction is applied as world-frame rotation deltas through the env
controller (0.5 rad per unit action), jaws held closed, re-measured every
step.  Later mate rounds re-null the xy shift this causes.
"""
import logging
import math
from typing import TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

logger = logging.getLogger(__name__)


class Output(TypedDict):
    tilt_before_deg: float
    tilt_after_deg: float
    yaw_before_deg: float
    yaw_after_deg: float


def _R(ctx, name):
    q = ctx.tool("sim.get_object_pose", object_name=name)["pose"]["rotation"]
    return Rotation.from_quat([q["x"], q["y"], q["z"], q["w"]]).as_matrix()


def _wrap(a, period):
    return (a + period / 2.0) % period - period / 2.0


def _errors(ctx, held, ref, sym):
    Rh = _R(ctx, held)
    z = Rh[:, 2]
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(z[2])))))
    yaw_err = 0.0
    if ref:
        Rr = _R(ctx, ref)
        yh = math.atan2(Rh[1, 0], Rh[0, 0])
        yr = math.atan2(Rr[1, 0], Rr[0, 0])
        yaw_err = math.degrees(_wrap(yr - yh, math.radians(sym)))
    return z, tilt, yaw_err


def run(ctx: NodeContext, held_name: str, ref_name: str = "", sym_deg: float = 180.0,
        min_tilt_deg: float = 0.4, min_yaw_deg: float = 0.5, max_tilt_deg: float = 40.0,
        max_steps: int = 30, gain: float = 1.0, max_rate_rad: float = 0.1) -> Output:
    z, t0, y0 = _errors(ctx, held_name, ref_name, sym_deg)
    t, y = t0, y0
    if t0 <= max_tilt_deg:
        best_t = t0
        for _ in range(max_steps):
            z, t, y = _errors(ctx, held_name, ref_name, sym_deg)
            if t > best_t + 2.0:
                # the part is slipping in the jaws instead of following the hand
                logger.warning("level aborted: cant growing", extra={"data": {"t0": t0, "t": t}})
                break
            best_t = min(best_t, t)
            if t < min_tilt_deg and abs(y) < min_yaw_deg:
                break
            rv = np.zeros(3)
            if t >= min_tilt_deg:
                axis = np.cross(z, [0.0, 0.0, 1.0])
                rv += axis / np.linalg.norm(axis) * math.radians(t)
            if abs(y) >= min_yaw_deg:
                rv += np.array([0.0, 0.0, math.radians(y)])
            # rate-limited: a 0.5 rad jump in one control step makes the part
            # slip in the jaws (measured 37 -> 95 deg on dev seed 8200092)
            n = float(np.linalg.norm(rv * gain))
            step = rv * gain * (min(1.0, max_rate_rad / n) if n > 0 else 0.0)
            a = np.clip(step / 0.5, -1.0, 1.0)
            ctx.tool("sim.apply_policy_action", action=[0.0, 0.0, 0.0, float(a[0]), float(a[1]), float(a[2]), 1.0])
        _, t, y = _errors(ctx, held_name, ref_name, sym_deg)
    logger.info("level_held", extra={"data": {"tilt": [t0, t], "yaw": [y0, y]}})
    return {"tilt_before_deg": t0, "tilt_after_deg": t, "yaw_before_deg": y0, "yaw_after_deg": y}
