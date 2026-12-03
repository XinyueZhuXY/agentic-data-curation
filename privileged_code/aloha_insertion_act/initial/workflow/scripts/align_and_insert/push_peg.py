"""Push the aligned peg along the socket axis, then report how deep its tip went.

The push is a straight, orientation-locked line of the peg hand along the
hole axis that the last look measured (``hole_axis_world``, pointing into the
socket), long enough to carry the tip from its stand-off to ``depth_m`` inside
the mouth; the line is laid on the last command, so the servo's steady offset
is carried along. The tip's depth afterwards comes from the hand's own pose and
the tip's place in the hand measured by that last look (inside the socket the
tip is hidden from every camera). With ``retreat`` the hand instead backs out
to the stand-off along the same axis, so a fresh look can re-align it.
"""

import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    depth_mm: float
    command: dict[str, Any]
    steps: int
    evidence: str


# ----------------------------------------------------------------------------- motion helpers (shared block)
# The arms are position servos: holding a pose means re-sending the LAST COMMAND, never the measured joints
# (re-commanding a sagged reading lets gravity ratchet the arm down). Every motion node therefore takes the
# last command ({"q": {arm: joints}, "grip": {arm: fraction}}) from the node before it and returns its own.
def _mat(pose: Any) -> np.ndarray:
    if isinstance(pose, dict) and "pose" in pose and "position" not in pose:
        pose = pose["pose"]
    q = pose["rotation"]
    m = np.eye(4)
    m[:3, :3] = Rotation.from_quat([q["x"], q["y"], q["z"], q["w"]]).as_matrix()
    m[:3, 3] = [pose["position"]["x"], pose["position"]["y"], pose["position"]["z"]]
    return m


def _pose(m: np.ndarray) -> dict[str, Any]:
    x, y, z, w = Rotation.from_matrix(m[:3, :3]).as_quat()
    return {"position": {"x": float(m[0, 3]), "y": float(m[1, 3]), "z": float(m[2, 3])},
            "rotation": {"w": float(w), "x": float(x), "y": float(y), "z": float(z)}}


def _err(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    c = (np.trace(a[:3, :3].T @ b[:3, :3]) - 1.0) / 2.0
    return float(np.linalg.norm(a[:3, 3] - b[:3, 3])), float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def _measured_joints(ctx: Any, arm: int) -> list:
    js = ctx.tool("robot.get_joint_state", arm_id=arm)
    return [float(j["position"]) for j in js["joints"]][:6]


def _tcp(ctx: Any, arm: int) -> np.ndarray:
    return _mat(ctx.tool("robot.get_ee_pose", arm_id=arm))


def _wps(plan: Any) -> list:
    plan = plan or {}
    traj = plan if "waypoints" in plan else (plan.get("trajectory") or {})   # this connector: waypoints at top level
    return [list(map(float, (w.get("positions") if isinstance(w, dict) else w)[:6])) for w in traj.get("waypoints") or []]


def _command(ctx: Any, command: Any) -> dict[str, Any]:
    """The last command, normalised; arms without one start from their measured joints."""
    command = command or {}
    q = {int(k): list(map(float, v)) for k, v in (command.get("q") or {}).items()}
    g = {int(k): float(v) for k, v in (command.get("grip") or {}).items()}
    poses = {int(k): v for k, v in (command.get("pose") or {}).items()}
    for arm in (0, 1):
        if arm not in q:
            q[arm] = _measured_joints(ctx, arm)
        if arm not in g:
            g[arm] = float(ctx.tool("robot.get_gripper", arm_id=arm).get("position", 0.0))
    return {"q": q, "grip": g, "pose": poses}


def _export(cmd: dict[str, Any]) -> dict[str, Any]:
    return {"q": {str(a): list(map(float, v)) for a, v in cmd["q"].items()},
            "grip": {str(a): float(v) for a, v in cmd["grip"].items()},
            "pose": {str(a): v for a, v in (cmd.get("pose") or {}).items()}}


def _commanded_pose(ctx: Any, cmd: dict[str, Any], arm: int) -> np.ndarray:
    """The TCP pose last commanded to this arm (its measured pose when no node recorded one)."""
    p = (cmd.get("pose") or {}).get(arm)
    return _mat(p) if p else _tcp(ctx, arm)


def _plan(ctx: Any, cmd: dict[str, Any], kind: str, arm: int, pose: dict[str, Any], speed: float,
          min_steps: int) -> tuple[list, dict[str, Any]]:
    try:
        if kind == "joint":
            p = ctx.tool("motion.plan_joint", arm_id=arm, target_pose=pose, max_joint_speed=float(speed),
                         min_steps=int(min_steps), start_joints=cmd["q"][arm])
        else:
            p = ctx.tool("motion.plan_linear", arm_id=arm, target_pose=pose, speed_mps=float(speed),
                         min_steps=int(min_steps), start_joints=cmd["q"][arm])
    except Exception as exc:  # a refusal is a pose this arm cannot take
        return [], {"ok": False, "reason": str(exc)[:200]}
    info = {k: v for k, v in (p or {}).items() if k not in ("trajectory", "waypoints", "joint_config")}
    ok = bool(info.get("ok", info.get("planned", True)))
    return (_wps(p) if ok else []), info


def run_both(ctx: Any, cmd: dict[str, Any], trajs: dict[int, list], grips: dict[int, float] | None = None) -> int:
    """Stream both arms in the same control steps; an arm without a trajectory holds its last command."""
    grips = {a: float((grips or {}).get(a, cmd["grip"][a])) for a in (0, 1)}
    tr = {a: (trajs.get(a) or [cmd["q"][a]]) for a in (0, 1)}
    n = max(len(tr[0]), len(tr[1]))
    tr = {a: tr[a] + [tr[a][-1]] * (n - len(tr[a])) for a in (0, 1)}
    ctx.tool("robot.execute_bimanual",
             left={"waypoints": [{"positions": q} for q in tr[0]]},
             right={"waypoints": [{"positions": q} for q in tr[1]]},
             grip_left=[grips[0]] * n, grip_right=[grips[1]] * n)
    for a in (0, 1):
        cmd["q"][a] = list(tr[a][-1])
        cmd["grip"][a] = grips[a]
    return n


def hold(ctx: Any, cmd: dict[str, Any], steps: int, grips: dict[int, float] | None = None) -> int:
    return run_both(ctx, cmd, {a: [cmd["q"][a]] * int(steps) for a in (0, 1)}, grips)


def wait_still(ctx: Any, cmd: dict[str, Any], tol_m: float = 0.0003, chunk: int = 3, max_steps: int = 24) -> int:
    prev = {a: _tcp(ctx, a) for a in (0, 1)}
    waited = 0
    while waited < max_steps:
        waited += hold(ctx, cmd, chunk)
        cur = {a: _tcp(ctx, a) for a in (0, 1)}
        if all(_err(prev[a], cur[a])[0] < tol_m for a in (0, 1)):
            break
        prev = cur
    return waited


def move_to(ctx: Any, cmd: dict[str, Any], targets: dict[int, dict[str, Any]], kind: str, speed: float,
            grips: dict[int, float] | None = None, correct_tol_m: float = 0.002, correct_tol_deg: float = 1.5,
            corrections: int = 1, min_steps: int = 8, fallback_joint_speed: float = 1.2) -> tuple[int, dict]:
    """Move the given arms to their target TCP poses together; then, from each hand's own pose reading,
    re-aim once at target + (target - reached) where a servo came to rest off its command."""
    steps, report = 0, {}
    trajs = {}
    for arm, pose in targets.items():
        wp, info = _plan(ctx, cmd, kind, arm, pose, speed, min_steps)
        if not wp and kind == "linear":
            wp, info = _plan(ctx, cmd, "joint", arm, pose, fallback_joint_speed, min_steps)
        if not wp:
            raise RuntimeError(f"no {kind} path for arm {arm} to {_pose(_mat(pose))['position']}: {info}")
        trajs[arm] = wp
        report[arm] = {"plan": info}
    steps += run_both(ctx, cmd, trajs, grips)
    for arm, pose in targets.items():
        cmd.setdefault("pose", {})[arm] = pose
    steps += wait_still(ctx, cmd)
    for _ in range(int(corrections)):
        fix = {}
        for arm, pose in targets.items():
            t, got = _mat(pose), _tcp(ctx, arm)
            dp, da = _err(got, t)
            report[arm]["reached"] = [dp, da]
            if dp > correct_tol_m or da > correct_tol_deg:
                aim = t.copy()
                aim[:3, 3] = t[:3, 3] + (t[:3, 3] - got[:3, 3])
                aim[:3, :3] = t[:3, :3] @ got[:3, :3].T @ t[:3, :3]
                wp, info = _plan(ctx, cmd, "linear", arm, _pose(aim), 0.1, 4)
                if wp:
                    fix[arm] = wp
                    cmd["pose"][arm] = _pose(aim)
        if not fix:
            break
        steps += run_both(ctx, cmd, fix)
        steps += wait_still(ctx, cmd)
    for arm, pose in targets.items():
        dp, da = _err(_tcp(ctx, arm), _mat(pose))
        report[arm]["final"] = [dp, da]
    return steps, report


def run(
    ctx: NodeContext,
    peg_hold: dict[str, Any],
    hole_world: list,
    hole_axis_world: list,
    tip_in_tcp: list,
    command: dict[str, Any] | None = None,
    depth_m: float = 0.04,
    standoff_m: float = 0.02,
    retreat: bool = False,
    speed_mps: float = 0.08,
    settle_steps: int = 10,
) -> Output:
    pa = int(peg_hold["arm_id"])
    if not hole_world or not tip_in_tcp:
        raise RuntimeError("push: no aligned look to push from (hole or tip unknown)")
    cmd = _command(ctx, command)
    mouth = np.asarray(hole_world, dtype=np.float64)
    into = np.asarray(hole_axis_world, dtype=np.float64)
    into /= np.linalg.norm(into)
    cur = _tcp(ctx, pa)
    tip = cur[:3, :3] @ np.asarray(tip_in_tcp) + cur[:3, 3]
    depth_now = float((tip - mouth) @ into)
    travel = (-standoff_m - depth_now) if retreat else (depth_m - depth_now)
    goal = _commanded_pose(ctx, cmd, pa)
    goal[:3, 3] = goal[:3, 3] + travel * into
    wp, info = _plan(ctx, cmd, "linear", pa, _pose(goal), speed_mps, 6)
    if not wp:
        raise RuntimeError(f"push: no straight line along the hole axis ({travel * 1000:.0f} mm): {info}")
    steps = run_both(ctx, cmd, {pa: wp})
    cmd["pose"][pa] = _pose(goal)
    steps += hold(ctx, cmd, settle_steps)
    after = _tcp(ctx, pa)
    tip_after = after[:3, :3] @ np.asarray(tip_in_tcp) + after[:3, 3]
    depth_after = float((tip_after - mouth) @ into)
    lateral = (tip_after - mouth) - depth_after * into
    log.info("push", extra={"data": {"retreat": retreat, "depth_before_mm": depth_now * 1000,
                                     "depth_after_mm": depth_after * 1000, "travel_mm": travel * 1000,
                                     "lateral_mm": float(np.linalg.norm(lateral) * 1000), "steps": steps}})
    route = "retreated" if retreat else ("pushed" if depth_after >= 0.5 * depth_m else "blocked")
    return {"route": route, "depth_mm": depth_after * 1000, "command": _export(cmd), "steps": steps,
            "evidence": f"{'retreat' if retreat else 'push'}: tip {depth_now * 1000:.1f} -> {depth_after * 1000:.1f} mm "
                        f"past the mouth (commanded {travel * 1000:.0f} mm), {steps} steps"}
