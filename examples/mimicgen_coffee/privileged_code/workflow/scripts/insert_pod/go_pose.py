"""Servo the hand to one pose and report where it actually came to rest.

``robot.go_to_pose`` raises when the OSC servo stalls or runs out of ticks
(e.g. a fingertip touching something). A stall short of the target is not
by itself a failure for a contact move, so it is caught and the measured
hand pose is returned with the remaining error; ``max_err_m`` turns a large
miss into a raise (with the numbers) for the subgraph's error exit.
"""

import logging
from typing import TypedDict

import numpy as np
from gap import NodeContext

logger = logging.getLogger(__name__)


class Output(TypedDict):
    reached: bool
    error_m: float
    hand_pose: dict


def run(
    ctx: NodeContext,
    pose: dict,
    tolerance: float = 0.004,
    max_steps: int = 120,
    max_err_m: float = 0.03,
    dz: float = 0.0,
) -> Output:
    target = {"position": dict(pose["position"]), "rotation": dict(pose["rotation"])}
    target["position"]["z"] = float(target["position"]["z"]) + float(dz)
    note = "ok"
    try:
        ctx.tool("robot.go_to_pose", pose=target, tolerance=float(tolerance), max_steps=int(max_steps))
    except Exception as exc:  # noqa: BLE001 - a stall is measured below, not trusted blindly
        note = str(exc)[:300]
    hand = ctx.tool("robot.get_ee_pose")["pose"]
    p = np.array([hand["position"][k] for k in "xyz"])
    t = np.array([target["position"][k] for k in "xyz"])
    err = float(np.linalg.norm(p - t))
    logger.info("go_pose", extra={"data": {"target": t.round(4).tolist(), "reached": p.round(4).tolist(),
                                           "err_mm": round(err * 1000, 2), "note": note}})
    if err > max_err_m:
        raise RuntimeError(f"go_pose: hand stopped {err * 1000:.1f} mm from target {t.round(3).tolist()} "
                           f"at {p.round(3).tolist()} ({note})")
    return {"reached": err <= max(tolerance, 0.005), "error_m": err, "hand_pose": hand}
