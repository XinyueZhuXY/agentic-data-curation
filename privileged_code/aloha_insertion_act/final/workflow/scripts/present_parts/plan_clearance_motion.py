"""Coarse approach: carry both held parts to a coaxial stand-off in the air (planning-held-object-motion).

Both hands keep the rotation they grasped with, so each part keeps its
attitude and the move is a translation (plus a small yaw of the peg hand about
the vertical so the peg's axis is antiparallel to the socket's). The socket's
mouth goes to ``mouth_point``; the peg's tip goes ``standoff_m`` in front of it
on the socket axis. Where each part sits in its hand comes from the grasp: the
part stayed where it was seen on the table, except across the jaws, where the
closing jaws centre it. The fine alignment that follows looks at both parts and
corrects what this prior gets wrong.
"""

import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    peg_hold: dict[str, Any]
    socket_hold: dict[str, Any]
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


def _in_hand(grasp: dict[str, Any]) -> dict[str, Any]:
    """Part centre / axis / ends in the TCP frame: where the part lay, re-centred across the jaws."""
    plan = grasp["plan"]
    tcp = _mat(grasp["tcp_at_grasp"])
    r = tcp[:3, :3]
    c = r.T @ (np.asarray(plan["center_world"]) - tcp[:3, 3])
    c[1] = 0.0                                    # the closing jaws centre the part between them
    ax = r.T @ np.asarray(plan["u"])
    half = 0.5 * float(plan["length_m"])
    return {"center_in_tcp": c.tolist(), "axis_in_tcp": ax.tolist(), "tip_in_tcp": (c + half * ax).tolist(),
            "rear_in_tcp": (c - half * ax).tolist(), "length_m": float(plan["length_m"]),
            "width_m": float(plan["width_m"]), "height_m": float(plan["height_m"]), "arm_id": int(grasp["arm_id"])}


def run(
    ctx: NodeContext,
    peg_grasp: dict[str, Any],
    socket_grasp: dict[str, Any],
    command: dict[str, Any] | None = None,
    mouth_point: list | None = None,
    standoff_m: float = 0.03,
    move_speed_mps: float = 0.25,
) -> Output:
    mouth_point = mouth_point or [0.0, 0.5, 0.12]
    cmd = _command(ctx, command)
    peg_h, sock_h = _in_hand(peg_grasp), _in_hand(socket_grasp)
    pa, sa = peg_h["arm_id"], sock_h["arm_id"]
    tp, ts = _tcp(ctx, pa), _tcp(ctx, sa)
    # socket: keep the hand's rotation; its mouth (the working end) goes to mouth_point
    e_s = ts[:3, :3] @ np.asarray(sock_h["axis_in_tcp"])
    e_s[2] = 0.0
    e_s /= np.linalg.norm(e_s)
    m = np.asarray(mouth_point, dtype=np.float64)
    ts_goal = ts.copy()
    ts_goal[:3, 3] = m - ts[:3, :3] @ np.asarray(sock_h["tip_in_tcp"])
    # peg: yaw the hand so the peg axis is antiparallel to the socket axis, then put its tip on the stand-off
    e_p = tp[:3, :3] @ np.asarray(peg_h["axis_in_tcp"])
    yaw = float(np.degrees(np.arctan2(np.cross(e_p[:2], -e_s[:2]), e_p[:2] @ -e_s[:2])))
    tp_goal = tp.copy()
    tp_goal[:3, :3] = Rotation.from_euler("z", yaw, degrees=True).as_matrix() @ tp[:3, :3]
    tp_goal[:3, 3] = (m + standoff_m * e_s) - tp_goal[:3, :3] @ np.asarray(peg_h["tip_in_tcp"])
    steps, rep = move_to(ctx, cmd, {sa: _pose(ts_goal), pa: _pose(tp_goal)}, "linear", move_speed_mps, corrections=1)
    log.info("present", extra={"data": {"steps": steps, "yaw_fix_deg": yaw, "moves": rep,
                                        "peg_in_hand": peg_h, "socket_in_hand": sock_h}})
    ev = (f"{steps} steps; peg hand yawed {yaw:.2f} deg; socket hand {rep[sa]['final'][0] * 1000:.1f} mm / "
          f"{rep[sa]['final'][1]:.1f} deg and peg hand {rep[pa]['final'][0] * 1000:.1f} mm / "
          f"{rep[pa]['final'][1]:.1f} deg from their stand-off poses")
    return {"route": "presented", "peg_hold": {**peg_h, "tcp_command": _pose(tp_goal)},
            "socket_hold": {**sock_h, "tcp_command": _pose(ts_goal)}, "command": _export(cmd),
            "steps": steps, "evidence": ev}
