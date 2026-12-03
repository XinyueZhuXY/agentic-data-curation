"""Bring an open hand to a hover above one cube, fingers down and square to its faces.

The arm is the plan's carrier for this cube (one that can both pick it and set
it down accurately in its slot), or the other arm on the retry after a failed
grasp (`other_arm`), falling back to the remaining arm and then to the cube's
other face pair when the planner cannot reach the hover. The hand is pre-rotated here so no rotation is blended into the later
straight descent. From the hover the wrist camera of that arm looks down at the
cube, which the next node uses to re-measure it up close.
"""

import json
import logging
import math
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)

TABLE_Z = 0.74
TCP_OFFSET = 0.12  # gripper centre along the end pose's +x
# end-pose axes for "fingers pointing down": x = -z_world, y = -x_world, z = +y_world
R_DOWN = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]])
CAMERAS = {0: "left_camera", 1: "right_camera"}


class Output(TypedDict):
    arm_id: int
    camera_name: str
    yaw_deg: float
    hover_tcp_z: float
    cube: dict


def fold(yaw: float) -> float:
    """A cube's heading is known modulo 90 degrees: fold into [-45, 45)."""
    return (yaw + 45.0) % 90.0 - 45.0


def down_rotation(yaw_deg: float) -> dict[str, float]:
    r = Rotation.from_euler("z", math.radians(yaw_deg)).as_matrix() @ R_DOWN
    x, y, z, w = Rotation.from_matrix(r).as_quat()
    return {"w": float(w), "x": float(x), "y": float(y), "z": float(z)}


def ee_pose(x: float, y: float, tcp_z: float, yaw_deg: float) -> dict[str, Any]:
    """End pose whose gripper centre is at (x, y, tcp_z) with the fingers pointing straight down."""
    return {"position": {"x": x, "y": y, "z": tcp_z + TCP_OFFSET}, "rotation": down_rotation(yaw_deg)}


def reachable(ctx: NodeContext, arm: int, pose: dict[str, Any]) -> bool:
    try:
        r = ctx.tool("robot.plan_to_pose", arm_id=arm, pose=pose)
    except Exception:  # noqa: BLE001
        return False
    return bool(r.get("reachable", False)) if isinstance(r, dict) else bool(r)


def _turned(pose: dict[str, Any], dyaw_deg: float) -> dict[str, Any]:
    """The same pose turned about the world vertical by dyaw_deg (fingers stay pointing down)."""
    q = pose["rotation"]
    r = Rotation.from_euler("z", math.radians(dyaw_deg)) * Rotation.from_quat([q["x"], q["y"], q["z"], q["w"]])
    x, y, z, w = r.as_quat()
    return {"position": dict(pose["position"]), "rotation": {"w": float(w), "x": float(x), "y": float(y), "z": float(z)}}


def _nudged(pose: dict[str, Any], dx: float = 0.0, dy: float = 0.0, dz: float = 0.0) -> dict[str, Any]:
    p = pose["position"]
    return {"position": {"x": p["x"] + dx, "y": p["y"] + dy, "z": p["z"] + dz}, "rotation": dict(pose["rotation"])}


def _variants(pose: dict[str, Any]) -> list[dict[str, Any]]:
    """Near-identical goals for when the planner refuses one: a few mm higher, a few degrees turned,
    a few mm aside. RoboTwin's planner is stochastic and refuses poses it accepted before."""
    out = [_nudged(pose, dz=dz) for dz in (0.004, 0.008)]
    out += [_turned(pose, d) for d in (3.0, -3.0, 6.0, -6.0)]
    out += [_nudged(pose, dx=dx, dy=dy) for dx, dy in ((0.003, 0), (-0.003, 0), (0, 0.003), (0, -0.003))]
    return out


def _estimate(ctx: NodeContext, arm: int, pose: dict[str, Any]) -> float | None:
    """Frames the planner expects for this motion from here (None: unreachable)."""
    try:
        r = ctx.tool("robot.plan_to_pose", arm_id=arm, pose=pose)
    except Exception:  # noqa: BLE001
        return None
    if not isinstance(r, dict) or not r.get("reachable", False):
        return None
    return float(r.get("frames_estimate") or 0.0)


def move(ctx: NodeContext, arm: int, poses: list, tries: int = 3, jitter: bool = True,
         max_frames: float | None = None) -> int:
    """Go to the first pose of `poses` the planner finds a path to (each tried `tries` times).

    A failed plan moves nothing, so retrying is safe. The later poses are the caller's
    fallbacks; when all of them are refused, near-identical variants of the first are tried.
    With `max_frames` (short local moves: a lift, a descent, a re-aim) a candidate whose
    planned path is much longer than such a move needs is skipped: that is the planner
    switching to another arm configuration, a swing whose path it does not check against
    the cubes (it once swept a placed cube off the table). If every candidate is long, the
    shortest is taken. Returns the index of the pose used (variants count as the first).
    """
    cands = list(enumerate(poses))
    if jitter:
        cands += [(0, v) for v in _variants(poses[0])]
    last = None
    if max_frames is not None:
        est = []
        for i, pose in cands:
            for _ in range(2):
                e = _estimate(ctx, arm, pose)
                if e is not None:
                    break
            if e is None:
                continue
            if e <= max_frames:
                try:
                    ctx.tool("robot.go_to_pose", arm_id=arm, pose=pose)
                    return i
                except Exception as ex:  # noqa: BLE001
                    last = ex
                    continue
            est.append((e, i, pose))
        for e, i, pose in sorted(est, key=lambda t: t[0]):
            try:
                ctx.tool("robot.go_to_pose", arm_id=arm, pose=pose)
                log.warning("long local move", extra={"data": {"frames_estimate": e, "max_frames": max_frames}})
                return i
            except Exception as ex:  # noqa: BLE001
                last = ex
        raise RuntimeError(f"planner found no path to any of {len(poses)} poses (and their variants) "
                           f"for arm {arm}: {last}")
    for n, (i, pose) in enumerate(cands):
        for _ in range(tries if n < len(poses) else 1):
            try:
                ctx.tool("robot.go_to_pose", arm_id=arm, pose=pose)
                return i
            except Exception as ex:  # noqa: BLE001
                last = ex
    raise RuntimeError(f"planner found no path to any of {len(poses)} poses (and their variants) "
                       f"for arm {arm}: {last}")


def _miss(ctx: NodeContext, arm: int, gx: float, gy: float) -> tuple[float, float]:
    """Target minus the gripper centre the arm actually reached (its own reading), in x and y."""
    p = ctx.tool("robot.get_tcp_pose", arm_id=arm)["pose"]["position"]
    return (gx - p["x"], gy - p["y"])


HOME_TCP = {0: (-0.300, -0.194, 0.942), 1: (0.305, -0.193, 0.941)}


def _park(ctx: NodeContext, arm: int) -> None:
    """Open the idle arm's jaws and send it home if a failed attempt left it out over the table."""
    try:
        if float(ctx.tool("robot.get_joint_state", arm_id=arm).get("gripper", 1.0)) < 0.9:
            ctx.tool("robot.open_gripper", arm_id=arm)
        p = ctx.tool("robot.get_tcp_pose", arm_id=arm)["pose"]["position"]
        h = HOME_TCP[arm]
        if math.dist((p["x"], p["y"], p["z"]), h) > 0.05:
            ctx.tool("robot.go_home", arm_id=arm)
    except Exception as e:  # noqa: BLE001
        log.warning("park failed", extra={"data": {"arm": arm, "error": str(e)[:200]}})


def _mat(pose: dict[str, Any]) -> np.ndarray:
    q, p = pose["rotation"], pose["position"]
    m = np.eye(4)
    m[:3, :3] = Rotation.from_quat([q["x"], q["y"], q["z"], q["w"]]).as_matrix()
    m[:3, 3] = [p["x"], p["y"], p["z"]]
    return m


def _corners_px(t_cam: np.ndarray, k: np.ndarray, c: dict, side: float) -> np.ndarray | None:
    """Pixels of the cube's top-face corners (axis-aligned square, a little enlarged: the yaw is
    not trusted here) as seen from camera pose t_cam; None if any is behind the camera."""
    h = side / 2 * 1.45 + 0.015  # any yaw, plus the head camera's uncertainty for a cut-off face
    z = TABLE_Z + side
    pts = np.array([[c["x"] + dx, c["y"] + dy, z, 1.0] for dx in (-h, h) for dy in (-h, h)])
    pc = (np.linalg.inv(t_cam) @ pts.T)[:3]
    if np.any(pc[2] < 0.05):
        return None
    uv = (k @ pc)[:2] / pc[2]
    return uv.T


def _look_pose(ctx: NodeContext, arm: int, c: dict, side: float, hover_tcp_z: float, yaw: float,
               margin_px: float = 4.0):
    """A hand pose from which the wrist camera sees the whole top face of the cube.

    The camera mount (end pose to camera) is read from one observation of this arm, never
    assumed. At the plain hover a cube far out to the side falls partly outside the wrist
    image (once 2.6 cm of a large cube's top was cut off, and its centre was measured 2 cm
    off); then the hand is offset and raised until the predicted top-face corners lie inside
    the image. Used only when the head camera saw the top face cut off. Returns (pose or
    None for "the plain hover is fine", diagnostics).
    """
    try:
        obs = ctx.tool("robot.get_observation")
        cams = obs["cameras"] if not isinstance(obs["cameras"], dict) else list(obs["cameras"].values())
        cam = next(x for x in cams if x["name"] == CAMERAS[arm])
        mount = np.linalg.inv(_mat(obs["arms"][arm]["ee_pose"])) @ _mat(cam["pose"])
        k = np.asarray(cam["intrinsics"], dtype=np.float64)
        w, h = 320.0, 240.0
    except Exception as e:  # noqa: BLE001
        return None, {"error": str(e)[:160]}

    def score(pose):
        uv = _corners_px(_mat(pose) @ mount, k, c, side)
        if uv is None:
            return 1e9
        over = np.maximum.reduce([margin_px - uv[:, 0], uv[:, 0] - (w - margin_px),
                                  margin_px - uv[:, 1], uv[:, 1] - (h - margin_px), np.zeros(4)])
        return float(over.max())

    plain = ee_pose(c["x"], c["y"], hover_tcp_z, yaw)
    s0 = score(plain)
    if s0 <= 0.0:
        return None, {"plain_overflow_px": s0}
    cands = []
    for dz in (0.0, 0.04, 0.08, 0.12):
        for dx in np.arange(-0.08, 0.0801, 0.02):
            for dy in np.arange(-0.08, 0.0801, 0.02):
                pose = ee_pose(c["x"] + dx, c["y"] + dy, hover_tcp_z + dz, yaw)
                sc = score(pose)
                cands.append((max(sc, 0.0), abs(dx) + abs(dy) + dz, pose, (float(dx), float(dy), dz)))
    cands.sort(key=lambda t: (t[0], t[1]))
    for sc, _, pose, off in cands[:6]:
        if reachable(ctx, arm, pose):
            return pose, {"plain_overflow_px": s0, "overflow_px": sc, "offset": off, "used": True}
    return None, {"plain_overflow_px": s0, "unreachable": True}


def run(ctx: NodeContext, cube: dict, plan: str, hover_m: float = 0.10, other_arm: bool = False) -> Output:
    plan = json.loads(plan) if isinstance(plan, str) else plan
    c = cube["center"]
    goal = plan["goals"][cube["rank"]]
    yaw = fold(float(cube["yaw_deg"]))
    first = int(plan.get("arms", {}).get(cube["rank"], 0 if (c["x"] + goal["x"]) / 2 < 0 else 1))
    if other_arm:  # the retry after a failed grasp: the other arm is a different reach entirely
        first = 1 - first
    other = yaw - 90.0 if yaw > 0 else yaw + 90.0
    chosen = None
    for y in (yaw, other):
        for h in (hover_m, 0.075, 0.05):  # lower hovers when the arm cannot reach high far forward
            hover_tcp_z = TABLE_Z + float(cube["side"]) + h
            hover = ee_pose(c["x"], c["y"], hover_tcp_z, y)
            for arm in (first, 1 - first):
                if reachable(ctx, arm, hover):
                    chosen = (arm, hover_tcp_z, hover, y)
                    break
            if chosen:
                break
        if chosen:
            break
    if chosen is None:
        raise RuntimeError(f"no arm reaches a hover over the {cube['rank']} cube at "
                           f"({c['x']:.3f}, {c['y']:.3f}) yaw {yaw:.1f}")
    arm, hover_tcp_z, hover, yaw = chosen
    _park(ctx, 1 - arm)
    # a top face cut off in the head camera (a cube at the edge of its view) leaves the
    # centre up to ~2 cm uncertain: then aim the wrist camera so the whole face is in view
    ext = cube.get("top_extent") or [cube["side"], cube["side"]]
    partial = bool(cube.get("clipped")) or min(ext) < 0.9 * float(cube["side"])
    look, look_info = (_look_pose(ctx, arm, c, float(cube["side"]), hover_tcp_z, yaw) if partial
                       else (None, {"partial": False}))
    ctx.tool("robot.open_gripper", arm_id=arm)
    if look is not None:
        try:
            move(ctx, arm, [look], tries=2, jitter=False)
        except Exception:  # noqa: BLE001  -- the plain hover is the fallback view
            look_info["used"] = False
            move(ctx, arm, [hover, _nudged(hover, dz=-0.02)])
    else:
        move(ctx, arm, [hover, _nudged(hover, dz=-0.02)])
    log.info("hover", extra={"data": {"arm": arm, "yaw": yaw, "hover_tcp_z": hover_tcp_z, "other_arm": other_arm,
                                      "look": look_info}})
    return {"arm_id": arm, "camera_name": CAMERAS[arm], "yaw_deg": yaw, "hover_tcp_z": hover_tcp_z,
            "cube": cube}
