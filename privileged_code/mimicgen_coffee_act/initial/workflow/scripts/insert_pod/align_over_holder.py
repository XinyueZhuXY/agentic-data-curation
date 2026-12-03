"""Bring the held pod's axis onto the holder's axis by looking (look, correct, look).

Same loop as aligning-held-tool-to-hole, with the scene cameras as the eyes:
the servo puts the hand (within its ~5 mm stop radius) where the registered
pod offset says the pod's axis lands on the holder's axis, the arm comes to
rest, the pod's lower wall is measured again (the same known-radius wall fit register_held_pod uses), and
the remaining pod-to-holder miss is corrected with a gain below 1 by a short
"nudge" (a target just past the servo's stop radius, sized from this arm's
measured response), until it is within ``tol_m`` - always ending on a look taken with the arm still. The
holder's axis is the one measured before the arm entered the view; it does
not move. Heights: the pod's bottom ``hover_clear`` above the rim.
"""

import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

logger = logging.getLogger(__name__)

# --- same held-pod measurement as register_held_pod.py (kept in step with it) ---
WALL_R0, WALL_TAPER = 0.0202, 0.05     # pod wall radius at its base, growth per metre of height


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




class Output(TypedDict):
    converged: bool
    xy_error_m: float
    rounds: int
    command_pose: dict
    pod_off: dict


def run(
    ctx: NodeContext,
    holder_center: dict,
    rim_z: float,
    pod_off: dict,
    rotation: dict,
    hover_clear: float = 0.010,
    tol_m: float = 0.0009,
    gain: float = 0.9,
    rounds: int = 4,
) -> Output:
    h = np.array([float(holder_center["x"]), float(holder_center["y"])])
    off = np.array([float(pod_off["x"]), float(pod_off["y"])])
    bottom_off = float(pod_off["z"])
    z = float(rim_z) + hover_clear - bottom_off
    # coarse: the servo gets the hand within ~5 mm of the hover pose
    pose = {"position": {"x": float(h[0] - off[0]), "y": float(h[1] - off[1]), "z": z}, "rotation": dict(rotation)}
    try:
        ctx.tool("robot.go_to_pose", pose=pose, max_steps=60)
    except Exception as exc:  # noqa: BLE001 - the look below decides
        logger.info("align", extra={"data": {"coarse": str(exc)[:120]}})
    hand = settle(ctx)
    hist: list = []
    err = float("inf")
    for i in range(int(rounds) + 1):
        hxy = np.array([hand["position"]["x"], hand["position"]["y"]])
        try:
            axis, bottom, n, fit = measure_pod(ctx.tool("robot.get_observation"), hand, hxy + off,
                                               bottom_off=bottom_off)
        except RuntimeError as exc:
            hist.append(f"look failed: {exc}")
            break
        off = axis - hxy                                  # where the pod sits in the hand now
        miss = axis - h
        err = float(np.hypot(*miss))
        hist.append({"err_mm": round(err * 1000, 2), "miss_mm": [round(float(v) * 1000, 2) for v in miss],
                     "n": n, "fit_mm": round(fit * 1000, 3),
                     "pod_above_rim_mm": round((bottom - float(rim_z)) * 1000, 1)})
        if err <= tol_m or i == int(rounds):
            break
        hand = nudge_xy(ctx, -gain * miss, rotation)
    command = {"position": {"x": float(hand["position"]["x"]), "y": float(hand["position"]["y"]),
                            "z": float(hand["position"]["z"])}, "rotation": dict(rotation)}
    logger.info("align", extra={"data": {"rounds": hist}})
    if not np.isfinite(err) or err > 0.003:
        raise RuntimeError(f"align: pod axis still {err * 1000:.1f} mm from the holder's axis after {len(hist)} looks")
    return {"converged": err <= tol_m, "xy_error_m": err, "rounds": len(hist), "command_pose": command,
            "pod_off": {"x": float(off[0]), "y": float(off[1]), "z": bottom_off}}
