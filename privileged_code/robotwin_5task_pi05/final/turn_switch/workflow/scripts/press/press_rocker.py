"""Press the raised end of a rocker switch with the closed gripper's fingertip, moving along the face's inward
normal.

The fingers (end-pose +x) point into the face pitched down by ``pitch_deg`` (a level hand cannot reach the
switch's height for most poses; a pitched one can, with ~2 mm tracking error), the hand's +y stays horizontal.
The fingertip sits ``tip_m`` along +x from the end pose (measured: first contact with the rocker at ~0.15 m).
The hand stops at a stand-off in front of the press point, is corrected for its landing error, then moves the
fingertip straight in to ``depth_m`` behind the press point's surface and backs out to the stand-off again. The
arm on the switch's side (leaning toward the side its face looks to) goes first; the other arm takes over when the
planner cannot reach, or when the first arm lands more than ``max_landing_m`` off its stand-off (the edge of its
reach). The perceived ``arm_id`` is only a hint; this node decides from the press geometry.
Whether the rocker went over is decided by a fresh look, not here.
"""

import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    arm_id: int
    frames: int
    evidence: str


def _vec(v: Any) -> np.ndarray:
    if isinstance(v, dict):
        return np.array([v["x"], v["y"], v["z"]], dtype=np.float64)
    return np.asarray(v, dtype=np.float64).reshape(3)


def _v3(a: np.ndarray) -> dict[str, float]:
    return {"x": float(a[0]), "y": float(a[1]), "z": float(a[2])}


def _pose(position: np.ndarray, rotation: np.ndarray) -> dict[str, Any]:
    x, y, z, w = Rotation.from_matrix(rotation).as_quat()
    return {"position": _v3(position), "rotation": {"w": float(w), "x": float(x), "y": float(y), "z": float(z)}}


def press_frame(n: np.ndarray, pitch_deg: float) -> np.ndarray:
    """End-pose rotation: +x into the face (along -n) pitched down, +y horizontal, +z up-ish."""
    up = np.array([0.0, 0.0, 1.0])
    a = -n
    k = np.cross(a, up)
    a = Rotation.from_rotvec(-np.radians(pitch_deg) * k / np.linalg.norm(k)).apply(a)
    x = a / np.linalg.norm(a)
    y = np.cross(up, x)
    y /= np.linalg.norm(y)
    return np.stack([x, y, np.cross(x, y)], axis=1)


def _press(ctx: NodeContext, arm: int, R: np.ndarray, ee_out: np.ndarray, ee_in: np.ndarray, p: np.ndarray,
           n: np.ndarray, x: np.ndarray, tip_m: float, max_landing_m: float) -> tuple[np.ndarray, float]:
    """Stand off (corrected for the landing error), press in, back out; returns the correction and the depth
    the fingertip reached past the press surface."""
    ctx.tool("robot.set_grip", arm_id=arm, fraction=0.0)
    ctx.tool("robot.go_to_pose", arm_id=arm, pose=_pose(ee_out, R))
    off = np.zeros(3)
    for _ in range(3):
        got = _vec(ctx.tool("robot.get_ee_pose", arm_id=arm)["pose"]["position"])
        err = ee_out - got
        if np.linalg.norm(err) <= 0.0015:
            break
        off = off + err
        ctx.tool("robot.go_to_pose", arm_id=arm, pose=_pose(ee_out + off, R))
    if np.linalg.norm(off) > max_landing_m or np.linalg.norm(err) > 0.004:
        # an arm this far off at the edge of its reach would press somewhere else than the raised end
        raise RuntimeError(f"landing error {np.round(1000 * off, 1).tolist()} mm (residual "
                           f"{1000 * np.linalg.norm(err):.1f} mm) at the stand-off")
    ctx.tool("robot.go_to_pose", arm_id=arm, pose=_pose(ee_in + off, R))
    ctx.tool("robot.wait_steps", frames=8)  # v1: hold the press so the rocker settles over (stable, visible end state)
    at = _vec(ctx.tool("robot.get_ee_pose", arm_id=arm)["pose"]["position"])
    reached = float((at - (p - tip_m * x)) @ -n)
    ctx.tool("robot.go_to_pose", arm_id=arm, pose=_pose(ee_out + off, R))
    return off, reached


def run(
    ctx: NodeContext,
    press_point: dict[str, float],
    face_normal: dict[str, float],
    arm_id: int,
    depth_m: float = 0.003,
    tip_m: float = 0.15,
    standoff_m: float = 0.05,
    pitch_deg: float = 40.0,
    frame_limit_reserve: int = 30,
    max_landing_m: float = 0.008,
    side_weight_m: float = 0.25,
) -> Output:
    n = _vec(face_normal)
    n[2] = 0.0
    n /= np.linalg.norm(n)
    p = _vec(press_point)
    R = press_frame(n, float(pitch_deg))
    x = R[:, 0]
    ee_out = p + float(standoff_m) * n - float(tip_m) * x
    ee_in = p - float(depth_m) * n - float(tip_m) * x
    fc = ctx.tool("robot.get_frame_count")
    if int(fc["frames"]) + 90 + int(frame_limit_reserve) > int(fc["frame_limit"]):
        raise RuntimeError(f"not enough frames left for a press: {fc['frames']} of {fc['frame_limit']} used")

    # arms whose planner can reach both the stand-off and the pressed-in pose from where they are now; first the
    # arm on the switch's side, shifted toward the side its face looks to (a switch facing straight ahead at the
    # left end is the left arm's, even when its face leans a hair to the right)
    # v5: the arm is chosen by the switch's side alone (x < 0 -> left), a cue the policy sees directly; the
    # face-angle term made demos near the middle use either arm for the same position (failure analysis)
    first = 0 if p[0] < 0 else 1
    arms = [first, 1 - first]
    tried = []
    order = []
    for a in arms:
        ok_out = bool(ctx.tool("robot.plan_to_pose", arm_id=a, pose=_pose(ee_out, R)).get("reachable"))
        ok_in = bool(ctx.tool("robot.plan_to_pose", arm_id=a, pose=_pose(ee_in, R)).get("reachable"))
        tried.append(f"arm {a} stand-off {ok_out} pressed {ok_in}")
        if ok_out:
            order.append((0 if ok_in else 1, len(order), a))
    if not order:
        raise RuntimeError(f"no arm reaches the stand-off {np.round(ee_out, 3).tolist()} ({'; '.join(tried)})")
    order = [a for _, _, a in sorted(order)]

    failures = []
    for arm in order:
        try:
            last = arm == order[-1]
            off, reached = _press(ctx, arm, R, ee_out, ee_in, p, n, x, float(tip_m),
                                  1.0 if last else float(max_landing_m))
            break
        except Exception as e:  # noqa: BLE001 -- a refused plan moves nothing; clear the arm and try the other
            failures.append(f"arm {arm}: {str(e)[:120]}")
            log.info("press attempt failed", extra={"data": {"arm": arm, "error": str(e)[:300]}})
            try:
                ctx.tool("robot.go_home", arm_id=arm)
            except Exception:  # noqa: BLE001
                pass
    else:
        raise RuntimeError(f"press failed on every arm: {' | '.join(failures)} ({'; '.join(tried)})")
    frames = int(ctx.tool("robot.get_frame_count")["frames"])
    notes = "; ".join(tried + failures)
    ev = (f"arm {arm} ({notes}), landing correction {np.round(1000 * off, 1).tolist()} mm, "
          f"fingertip reached {1000 * reached:.1f} mm past the press surface (target {1000 * depth_m:.1f}), "
          f"frames {frames}")
    log.info("press", extra={"data": {"evidence": ev}})
    return {"route": "pressed", "arm_id": int(arm), "frames": frames, "evidence": ev}
