"""Centre the open jaws on the pod's axis before they close.

The servo leaves the hand up to ~5 mm from where it was sent, and jaws closing
off-centre shove the pod with the first finger to touch it - the pod is
pinched high up, so it tips in the grasp, and a pod tipped by a few degrees
jams in the holder. With the jaws open around the pod, the hand is nudged
horizontally (short moves sized from this arm's measured servo response)
until its axis is within ``tol_m`` of the pod's perceived axis, at rest.
"""

import logging
from typing import TypedDict

import numpy as np
from gap import NodeContext

logger = logging.getLogger(__name__)


class Output(TypedDict):
    hand_pose: dict
    xy_error_m: float
    rounds: int


def settle(ctx: NodeContext, max_steps: int = 8, still_m: float = 0.0002) -> dict:
    """Step until two consecutive hand readings agree: the servo returns while the arm still coasts."""
    prev = ctx.tool("robot.get_ee_pose")["pose"]
    for _ in range(int(max_steps)):
        ctx.tool("robot.wait_steps", steps=1)
        cur = ctx.tool("robot.get_ee_pose")["pose"]
        moved = np.linalg.norm([cur["position"][k] - prev["position"][k] for k in "xyz"])
        prev = cur
        if moved < still_m:
            break
    return prev


# robot.go_to_pose stops once within ~5 mm of its target, so a move shorter than that needs a target
# placed past the stop radius. Measured on this arm (hand at rest, horizontal moves): a target
# STOP_RADIUS + e beyond the hand moves it NUDGE_A + NUDGE_B * e once it has come to rest again.
STOP_RADIUS, NUDGE_A, NUDGE_B = 0.005, 0.00065, 1.5


def nudge_xy(ctx: NodeContext, dxy: np.ndarray, rotation: dict) -> dict:
    """Move the hand horizontally by ``dxy`` (metres; >= ~1 mm) and return its pose at rest."""
    hand = ctx.tool("robot.get_ee_pose")["pose"]
    p = np.array([hand["position"][k] for k in "xyz"])
    dist = float(np.hypot(*dxy))
    u = np.array([dxy[0], dxy[1], 0.0]) / max(dist, 1e-9)
    if dist > STOP_RADIUS + NUDGE_A:
        t = p + u * (dist + 0.6 * STOP_RADIUS)          # long move: aim past the point by part of the stop radius
    else:
        extra = float(np.clip((dist - NUDGE_A) / NUDGE_B, 0.0003, 0.004))
        t = p + u * (STOP_RADIUS + extra)
    pose = {"position": {"x": float(t[0]), "y": float(t[1]), "z": float(p[2])}, "rotation": dict(rotation)}
    try:
        ctx.tool("robot.go_to_pose", pose=pose, max_steps=20)
    except Exception:  # noqa: BLE001 - where it came to rest is read below
        pass
    return settle(ctx)



def run(ctx: NodeContext, pod_top: dict, rotation: dict, tol_m: float = 0.0008, rounds: int = 3,
        gain: float = 0.9) -> Output:
    target = np.array([float(pod_top["x"]), float(pod_top["y"])])
    hand = settle(ctx)
    hist = []
    err = 0.0
    for i in range(int(rounds) + 1):
        miss = target - np.array([hand["position"]["x"], hand["position"]["y"]])
        err = float(np.hypot(*miss))
        hist.append(round(err * 1000, 2))
        if err <= tol_m or i == int(rounds):
            break
        hand = nudge_xy(ctx, gain * miss, rotation)
    logger.info("center_on_pod", extra={"data": {"xy_err_mm": hist}})
    return {"hand_pose": hand, "xy_error_m": err, "rounds": len(hist)}
