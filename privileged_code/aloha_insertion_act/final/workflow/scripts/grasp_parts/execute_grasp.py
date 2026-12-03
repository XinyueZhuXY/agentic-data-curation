"""Execute both grasps in the same control steps (picking-objects-by-axis execute_grasp, two hands).

Per hand, the skill's order: pre-rotate at the stand-off (joint move, jaws
opening), a straight orientation-locked line to the grasp, check arrival from
the hand's own pose reading (re-aiming once where a servo came to rest off its
command), close, lift straight up. Both hands run every phase together through
``robot.execute_bimanual`` so the episode's step budget is spent once. The jaw
reading after the close tells an empty close (at the stop) from a held part.
Nothing here reads simulator state.
"""

import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    peg_grasp: dict[str, Any]
    socket_grasp: dict[str, Any]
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
    peg_plan: dict[str, Any],
    socket_plan: dict[str, Any],
    command: dict[str, Any] | None = None,
    open_grip: float = 1.0,
    closed_grip: float = 0.0,
    hover_joint_speed: float = 1.6,
    approach_speed_mps: float = 0.15,
    lift_speed_mps: float = 0.15,
    close_steps: int = 25,
    reach_tol_m: float = 0.006,
    reach_tol_deg: float = 5.0,
    empty_grip_below: float = 0.12,
) -> Output:
    plans = {int(peg_plan["arm_id"]): ("peg", peg_plan), int(socket_plan["arm_id"]): ("socket", socket_plan)}
    if set(plans) != {0, 1}:
        raise RuntimeError(f"grasp: both parts were assigned to the same arm {list(plans)}")
    cmd = _command(ctx, command)
    steps = 0
    open_g = {0: open_grip, 1: open_grip}
    shut_g = {0: closed_grip, 1: closed_grip}

    # 1. pre-rotate at the stand-off, jaws opening on the way
    n, hover = move_to(ctx, cmd, {a: p["standoff_pose"] for a, (_, p) in plans.items()}, "joint",
                       hover_joint_speed, grips=open_g, corrections=0, min_steps=10)
    steps += n
    # 2. straight, orientation-locked line to the grasp; re-aim once from the hand's own reading
    n, approach = move_to(ctx, cmd, {a: p["grasp_pose"] for a, (_, p) in plans.items()}, "linear",
                          approach_speed_mps, grips=open_g, corrections=1)
    steps += n
    reached = {}
    for arm, (role, p) in plans.items():
        got = _tcp(ctx, arm)
        dp, da = _err(got, _mat(p["grasp_pose"]))
        reached[role] = {"tcp_at_grasp": _pose(got), "reach_error_m": dp, "reach_error_deg": da,
                         "first_reach": approach[arm].get("reached")}
    bad = [r for r, v in reached.items() if v["reach_error_m"] > reach_tol_m or v["reach_error_deg"] > reach_tol_deg]
    if bad:
        raise RuntimeError("grasp: hand(s) " + ", ".join(
            f"{r} {reached[r]['reach_error_m'] * 1000:.1f} mm / {reached[r]['reach_error_deg']:.1f} deg" for r in bad)
            + " off the grasp pose before closing")

    # 3. close both, 4. lift both straight up (the commanded pose raised, not the sagged reading)
    steps += hold(ctx, cmd, close_steps, shut_g)
    lifts = {}
    for arm, (role, p) in plans.items():
        lift = _mat(p["grasp_pose"])
        lift[:3, 3] = _mat(p["lift_pose"])[:3, 3]
        lifts[arm] = _pose(lift)
    n, lift_rep = move_to(ctx, cmd, lifts, "linear", lift_speed_mps, grips=shut_g, corrections=0)
    steps += n

    out = {}
    for arm, (role, p) in plans.items():
        g = float(ctx.tool("robot.get_gripper", arm_id=arm).get("position", 0.0))
        out[role] = {**reached[role], "arm_id": arm, "jaw_reading": g, "empty": g < empty_grip_below,
                     "tcp_lifted": _pose(_tcp(ctx, arm)), "plan": p}
    log.info("grasp executed", extra={"data": {"steps": steps, "hover": hover, "approach": approach, "lift": lift_rep,
                                               "peg": {k: v for k, v in out["peg"].items() if k != "plan"},
                                               "socket": {k: v for k, v in out["socket"].items() if k != "plan"}}})
    empty = [r for r in ("peg", "socket") if out[r]["empty"]]
    route = "grasped" if not empty else "missed"
    ev = (f"{steps} steps; peg hand reached {out['peg']['reach_error_m'] * 1000:.1f} mm, jaw {out['peg']['jaw_reading']:.3f}; "
          f"socket hand reached {out['socket']['reach_error_m'] * 1000:.1f} mm, jaw {out['socket']['jaw_reading']:.3f}"
          + (f"; EMPTY: {empty}" if empty else ""))
    return {"route": route, "peg_grasp": out["peg"], "socket_grasp": out["socket"], "command": _export(cmd),
            "steps": steps, "evidence": ev}
