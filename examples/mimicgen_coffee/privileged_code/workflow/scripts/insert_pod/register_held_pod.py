"""Measure where the held pod actually sits in the hand, from the scene cameras.

Closing the jaws and lifting can shift the pod in the hand by several mm
(it is pinched high up, near its top), so the pre-grasp estimate is only a
prior. With the arm at rest, the pod's lower part - below the fingertips - is
seen by the scene cameras. Its side-wall points are fitted with the pod's
KNOWN radius profile (r grows linearly with height above its base), which
gives the axis of the part that will enter the holder first; the lowest wall
point gives the pod's bottom. Both are returned relative to the hand frame
(``pod_off``: axis XY minus hand XY, bottom Z minus hand Z) - the held-object
registration that the alignment and the insertion depth are computed from.
"""

import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

logger = logging.getLogger(__name__)

WALL_R0, WALL_TAPER = 0.0202, 0.05     # pod wall radius at its base, growth per metre of height


class Output(TypedDict):
    pod_off: dict
    hand_pose: dict
    n_points: int
    fit_mm: float
    source: str


def _world(cam: dict[str, Any]) -> np.ndarray:
    d = np.asarray(cam["depth"], dtype=np.float64)
    k = np.asarray(cam["intrinsics"], dtype=np.float64)
    h, w = d.shape
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    pc = np.stack([(u - k[0, 2]) * d / k[0, 0], (v - k[1, 2]) * d / k[1, 1], d], axis=-1)
    q, t = cam["pose"]["rotation"], cam["pose"]["position"]
    rm = Rotation.from_quat([q["x"], q["y"], q["z"], q["w"]]).as_matrix()
    return pc @ rm.T + np.array([t["x"], t["y"], t["z"]])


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


def measure_pod(observation: dict[str, Any], hand: dict, guess_xy: np.ndarray,
                cameras: tuple = ("agentview", "frontview"),
                bottom_off: float | None = None) -> tuple[np.ndarray, float, int, float]:
    """Axis XY and bottom Z of the held pod from the scene cameras (raises when it is not seen).

    Looks in a cylinder around ``guess_xy`` between the fingertips and (when the
    pod's bottom offset is already registered) just below the pod's bottom, so the
    holder's rim right under a hovering pod stays out of the window.
    """
    hz = float(hand["position"]["z"])
    z_lo = hz - 0.175 if bottom_off is None else hz + float(bottom_off) - 0.005
    cams = observation.get("cameras") or []
    if isinstance(cams, dict):
        cams = list(cams.values())
    pts = []
    for cam in cams:
        if cam.get("name") not in cameras:
            continue
        w = _world(cam)
        rgb = np.asarray(cam["rgb"]).astype(np.int32)
        valid = np.isfinite(w).all(axis=-1) & (np.asarray(cam["depth"]) > 0)
        not_robot = (rgb[..., 2] < rgb[..., 0] + 25) & (rgb.max(axis=-1) > 60)   # the hand/fingers are dark blue
        not_red = ~((rgb[..., 0] > rgb[..., 1] + 50) & (rgb[..., 0] > rgb[..., 2] + 50))   # the holder
        r = np.hypot(w[..., 0] - guess_xy[0], w[..., 1] - guess_xy[1])
        m = valid & not_robot & not_red & (r < 0.034) & (w[..., 2] > z_lo) & (w[..., 2] < hz - 0.112)
        pts.append(w[m])
    p = np.concatenate(pts) if pts else np.zeros((0, 3))
    if len(p) < 80:
        raise RuntimeError(f"held pod not seen ({len(p)} points below the fingertips)")
    bottom = float(np.percentile(p[:, 2], 0.5))
    wall = p[(p[:, 2] > bottom + 0.003) & (p[:, 2] < min(bottom + 0.026, hz - 0.118))]
    if len(wall) < 60:
        raise RuntimeError(f"held pod wall not seen ({len(wall)} points)")
    r_of = WALL_R0 + WALL_TAPER * (wall[:, 2] - bottom)

    def res(c: np.ndarray) -> np.ndarray:
        return np.hypot(wall[:, 0] - c[0], wall[:, 1] - c[1]) - r_of

    coarse = least_squares(res, guess_xy, loss="linear")           # smooth basin: converges from mm-off guesses
    sol = least_squares(res, coarse.x, loss="soft_l1", f_scale=0.0005)
    fit = float(np.median(np.abs(res(sol.x))))
    if fit > 0.0015 or np.hypot(*(sol.x - guess_xy)) > 0.02:
        raise RuntimeError(f"held pod fit unreliable (residual {fit * 1000:.2f} mm, "
                           f"{np.hypot(*(sol.x - guess_xy)) * 1000:.1f} mm from the guess)")
    return sol.x, bottom, int(len(wall)), fit


def run(ctx: NodeContext, pod_in_hand: dict, pod_height: float) -> Output:
    hand = settle(ctx)
    hxy = np.array([hand["position"]["x"], hand["position"]["y"]])
    prior = np.array([float(pod_in_hand["x"]), float(pod_in_hand["y"])])
    prior_bottom = float(pod_in_hand["z"]) - float(pod_height)            # pod bottom relative to the hand
    obs = ctx.tool("robot.get_observation")
    try:
        axis, bottom, n, fit = measure_pod(obs, hand, hxy + prior)
        off = {"x": float(axis[0] - hxy[0]), "y": float(axis[1] - hxy[1]),
               "z": float(bottom - float(hand["position"]["z"]))}
        src = "measured"
    except RuntimeError as exc:
        logger.info("register_held_pod", extra={"data": {"fallback": str(exc)}})
        off, n, fit, src = {"x": float(prior[0]), "y": float(prior[1]), "z": prior_bottom}, 0, float("nan"), "prior"
    logger.info("register_held_pod", extra={"data": {
        "source": src, "pod_off_mm": [round(off[k] * 1000, 2) for k in "xyz"],
        "prior_mm": [round(prior[0] * 1000, 2), round(prior[1] * 1000, 2), round(prior_bottom * 1000, 2)],
        "n": n, "fit_mm": round(fit * 1000, 3) if np.isfinite(fit) else None}})
    return {"pod_off": off, "hand_pose": hand, "n_points": n, "fit_mm": fit * 1000 if np.isfinite(fit) else -1.0,
            "source": src}
