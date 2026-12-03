"""Bring the held peg's tip onto the held socket's axis by looking (aligning-held-tool-to-hole).

Adapted to this cell: both parts are held in the air in view of the fixed
scene cameras (top, angle, front_close, both pillars), which see the socket's
mouth and the peg's tip in the same frames, so a camera's error moves both
together. One look:

1. Every fixed camera's depth is lifted to world points; the socket is the
   blue points and the peg the red points well above the table and near where
   the hands hold them (the red pin inside the socket is cut out with the
   socket's own tube volume).
2. Each part is a box of known cross-section (socket 44 mm, peg 20 mm). Its
   axis is refined from its flat faces: the top face's plane gives the pitch,
   the best-seen side face the yaw (planes read to a fraction of a millimetre
   in depth; a PCA axis is biased by where the fingers hide a face).
3. Cross-section centre from the extreme face planes (top face, side faces),
   ends from the extreme points along the axis: the socket's mouth and the
   peg's tip.
4. Offsets of the peg's axis where it crosses the mouth plane, in the socket
   frame: sideways, height; stand-off of the tip (+ = still outside); the
   angle between the axes.

The loop: look -> move the peg hand (turn about the seen tip by ``gain`` of the
tilt, shift by ``gain`` of the offset, keep the stand-off) -> look ... until
within tolerance; the last round only looks. No simulator state is read.
"""

import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.ndimage import binary_erosion
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    converged: bool
    rounds: int
    sideways_mm: float
    height_mm: float
    standoff_mm: float
    tilt_deg: float
    hole_world: list
    hole_axis_world: list
    tip_world: list
    peg_axis_world: list
    final_pose: dict[str, Any]
    command: dict[str, Any]
    tip_in_tcp: list
    looks: list
    steps: int
    evidence: str


FIXED_CAMERAS = ("top", "angle", "front_close", "left_pillar", "right_pillar")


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


# ----------------------------------------------------------------------------- perception
def _world_points(cam: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    depth = np.asarray(cam["depth"], dtype=np.float64)
    k = np.asarray(cam["intrinsics"], dtype=np.float64)
    h, w = depth.shape
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    valid = np.isfinite(depth) & (depth > 0) & (depth < 5.0)
    z = np.where(valid, depth, 0.0)
    pc = np.stack([(us - k[0, 2]) * z / k[0, 0], (vs - k[1, 2]) * z / k[1, 1], z], axis=-1)
    m = np.asarray(cam["pose_mat"], dtype=np.float64)
    return pc @ m[:3, :3].T + m[:3, 3], valid


def _colour_points(cameras: Any, near: dict[str, np.ndarray], radius: float, min_z: float) -> dict[str, np.ndarray]:
    cams = cameras if isinstance(cameras, list) else list((cameras or {}).values())
    out: dict[str, list] = {"red": [], "blue": []}
    for cam in cams:
        if cam.get("name") not in FIXED_CAMERAS:
            continue
        world, valid = _world_points(cam)
        rgb = np.asarray(cam["rgb"], dtype=np.float64)
        r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
        masks = {"red": (r > 40) & (r > 2.2 * g) & (r > 2.2 * b),
                 "blue": (b > 40) & (b > 2.2 * r) & (b > 2.2 * g)}
        for col, m in masks.items():
            # edge pixels blend two surfaces (colour of one, depth of the other): keep the interior only
            m = binary_erosion(m, structure=np.ones((3, 3), dtype=bool))
            m = m & valid & (world[..., 2] > min_z)
            if not m.any():
                continue
            pts = world[m]
            pts = pts[np.linalg.norm(pts - near[col], axis=1) < radius]
            if len(pts):
                out[col].append(pts)
    return {k: (np.concatenate(v) if v else np.zeros((0, 3))) for k, v in out.items()}


def _frame_from_axis(e: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    e = e / np.linalg.norm(e)
    up = np.array([0.0, 0.0, 1.0])
    w = up - (up @ e) * e
    w /= np.linalg.norm(w)
    s = np.cross(e, w)
    return e, s, w


def _plane_slope(x: np.ndarray, y: np.ndarray, z: np.ndarray, trim_m: float = 0.0015) -> np.ndarray | None:
    """Least-squares plane z = a + b x + c y with iterative trimming of outliers."""
    keep = np.ones(len(z), dtype=bool)
    coef = None
    for _ in range(4):
        if keep.sum() < 20 or np.ptp(x[keep]) < 0.03:
            return coef
        A = np.column_stack([np.ones(keep.sum()), x[keep], y[keep]])
        coef = np.linalg.lstsq(A, z[keep], rcond=None)[0]
        res = np.abs(z - (coef[0] + coef[1] * x + coef[2] * y))
        new = res < max(trim_m, 2.5 * np.median(res[keep]))
        if np.array_equal(new, keep):
            break
        keep = new
    return coef


def _fit_box(pts: np.ndarray, e0: np.ndarray, half: float, gate_m: float = 0.012) -> dict[str, Any] | None:
    """Axis, cross-section centre and end extents of a held square bar seen on its top and side faces."""
    if len(pts) < 40:
        return None
    e = e0 / np.linalg.norm(e0)
    o = np.median(pts, axis=0)
    for _ in range(3):
        e, s, w = _frame_from_axis(e)
        d = pts - o
        E, S, W = d @ e, d @ s, d @ w
        # gate to the bar's cross-section around the median line (drops stray points of other surfaces)
        inb = (np.abs(S - np.median(S)) < half + gate_m) & (np.abs(W - np.median(W)) < half + gate_m)
        E, S, W = E[inb], S[inb], W[inb]
        if len(E) < 40:
            return None
        # top face: the highest dense layer of W; its plane gives the axis' pitch
        w_hi = np.percentile(W, 98.0)
        top = W > w_hi - 0.004
        coef = _plane_slope(E[top], S[top], W[top])
        if coef is not None:
            e = e + coef[1] * w
        # the better-seen side face (below the top layer): its plane gives the yaw
        s_hi, s_lo = np.percentile(S, 98.0), np.percentile(S, 2.0)
        below = W < w_hi - 0.005
        side_hi, side_lo = below & (S > s_hi - 0.003), below & (S < s_lo + 0.003)
        side = side_hi if side_hi.sum() >= side_lo.sum() else side_lo
        coef = _plane_slope(E[side], W[side], S[side])
        if coef is not None:
            e = e + coef[1] * s
        e = e / np.linalg.norm(e)
        o = o + np.median(S) * s + np.median(W) * w
    e, s, w = _frame_from_axis(e)
    d = pts - o
    E, S, W = d @ e, d @ s, d @ w
    inb = (np.abs(S) < half + gate_m) & (np.abs(W) < half + gate_m)
    E, S, W = E[inb], S[inb], W[inb]
    s_lo, s_hi = np.percentile(S, [1.0, 99.0])
    w_hi = np.percentile(W, 99.0)
    cs = 0.5 * (s_lo + s_hi)
    cw = w_hi - half
    e_lo, e_hi = np.percentile(E, [0.5, 99.5])
    line_pt = o + cs * s + cw * w
    return {"axis": e, "s": s, "w": w, "line_point": line_pt, "e_lo": float(e_lo), "e_hi": float(e_hi),
            "end_hi": line_pt + e_hi * e, "end_lo": line_pt + e_lo * e, "width": float(s_hi - s_lo),
            "n": int(len(E))}


def look(ctx: Any, peg_prior: dict[str, Any], sock_prior: dict[str, Any], radius: float = 0.16,
         min_z: float = 0.03, sock_half: float = 0.022, peg_half: float = 0.010) -> dict[str, Any]:
    obs = ctx.tool("robot.get_observation")
    near = {"red": peg_prior["center"], "blue": sock_prior["center"]}
    pts = _colour_points(obs["cameras"], near, radius, min_z)
    sock = _fit_box(pts["blue"], sock_prior["axis"], sock_half)
    if sock is None:
        return {"ok": False, "why": f"socket not seen ({len(pts['blue'])} blue points)"}
    # the socket's axis points from its rear toward the mouth (toward the peg)
    if sock["axis"] @ sock_prior["axis"] < 0:
        sock = _fit_box(pts["blue"], -sock["axis"], sock_half)
    mouth = sock["end_hi"]
    # cut red points inside the socket's tube (the pin, or peg already inside)
    red = pts["red"]
    if len(red):
        d = red - sock["line_point"]
        inside = ((np.abs(d @ sock["s"]) < sock_half) & (np.abs(d @ sock["w"]) < sock_half)
                  & (d @ sock["axis"] < sock["e_hi"] - 0.001) & (d @ sock["axis"] > sock["e_lo"]))
        red_out = red[~inside]
    else:
        red_out = red
    peg = _fit_box(red_out, peg_prior["axis"], peg_half)
    if peg is None:
        return {"ok": False, "why": f"peg not seen ({len(red_out)} red points outside the socket)"}
    if peg["axis"] @ peg_prior["axis"] < 0:
        peg = _fit_box(red_out, -peg["axis"], peg_half)
    tip = peg["end_hi"]                     # the peg's axis points from its rear toward the tip
    e_s, s_s, w_s = sock["axis"], sock["s"], sock["w"]
    # where the peg's axis crosses the mouth plane
    denom = peg["axis"] @ e_s
    t = ((mouth - peg["line_point"]) @ e_s) / denom if abs(denom) > 1e-6 else 0.0
    cross = peg["line_point"] + t * peg["axis"]
    off = cross - mouth
    tilt = float(np.degrees(np.arccos(np.clip(-(peg["axis"] @ e_s), -1.0, 1.0))))
    return {"ok": True, "mouth": mouth, "tip": tip, "socket_axis": e_s, "s": s_s, "w": w_s,
            "peg_axis": peg["axis"], "peg_line_point": peg["line_point"],
            "sideways": float(off @ s_s), "height": float(off @ w_s), "standoff": float((tip - mouth) @ e_s),
            "tilt_deg": tilt, "socket_width": sock["width"], "peg_width": peg["width"],
            "n_blue": sock["n"], "n_red": peg["n"], "n_red_inside": int(len(red) - len(red_out)),
            "socket_center": sock["line_point"] + 0.5 * (sock["e_lo"] + sock["e_hi"]) * e_s,
            "peg_center": peg["line_point"] + 0.5 * (peg["e_lo"] + peg["e_hi"]) * peg["axis"]}


def _summary(lk: dict[str, Any]) -> dict[str, Any]:
    if not lk.get("ok"):
        return {"ok": False, "why": lk.get("why")}
    return {"ok": True, "sideways_mm": round(lk["sideways"] * 1000, 2), "height_mm": round(lk["height"] * 1000, 2),
            "standoff_mm": round(lk["standoff"] * 1000, 2), "tilt_deg": round(lk["tilt_deg"], 2),
            "mouth": [round(float(v), 4) for v in lk["mouth"]], "tip": [round(float(v), 4) for v in lk["tip"]],
            "socket_axis": [round(float(v), 4) for v in lk["socket_axis"]],
            "peg_axis": [round(float(v), 4) for v in lk["peg_axis"]],
            "socket_width_mm": round(lk["socket_width"] * 1000, 1), "peg_width_mm": round(lk["peg_width"] * 1000, 1),
            "n_blue": lk["n_blue"], "n_red": lk["n_red"], "n_red_inside": lk["n_red_inside"]}


def _rotation_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(a @ b)
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3)
    ang = np.arctan2(np.linalg.norm(v), c)
    return Rotation.from_rotvec(v / np.linalg.norm(v) * ang).as_matrix()


def run(
    ctx: NodeContext,
    peg_hold: dict[str, Any],
    socket_hold: dict[str, Any],
    command: dict[str, Any] | None = None,
    standoff_m: float = 0.02,
    tolerance_m: float = 0.0015,
    tolerance_deg: float = 1.5,
    standoff_tolerance_m: float = 0.008,
    gain: float = 0.9,
    rot_gain: float = 0.9,
    max_step_m: float = 0.03,
    max_step_deg: float = 10.0,
    max_rounds: int = 4,
    move_speed_mps: float = 0.08,
) -> Output:
    pa, sa = int(peg_hold["arm_id"]), int(socket_hold["arm_id"])
    cmd = _command(ctx, command)
    steps = 0

    def priors() -> tuple[dict, dict]:
        tp, ts = _tcp(ctx, pa), _tcp(ctx, sa)
        pc = tp[:3, :3] @ np.asarray(peg_hold["center_in_tcp"]) + tp[:3, 3]
        pax = tp[:3, :3] @ np.asarray(peg_hold["axis_in_tcp"])
        sc = ts[:3, :3] @ np.asarray(socket_hold["center_in_tcp"]) + ts[:3, 3]
        sax = ts[:3, :3] @ np.asarray(socket_hold["axis_in_tcp"])
        return {"center": pc, "axis": pax}, {"center": sc, "axis": sax}

    looks = []
    lk: dict[str, Any] = {"ok": False}
    rounds = 0
    converged = False
    for rnd in range(max(1, int(max_rounds))):
        rounds = rnd + 1
        pp, sp = priors()
        lk = look(ctx, pp, sp)
        looks.append(_summary(lk))
        if not lk.get("ok"):
            break
        within = (abs(lk["sideways"]) <= tolerance_m and abs(lk["height"]) <= tolerance_m
                  and lk["tilt_deg"] <= tolerance_deg and abs(lk["standoff"] - standoff_m) <= standoff_tolerance_m)
        if within:
            converged = True
            break
        if rnd == max_rounds - 1:
            break                                      # the last round only looks
        # turn about the seen tip so the peg axis runs antiparallel to the socket axis, then shift the tip
        # onto the socket axis at standoff_m in front of the mouth
        cur = _tcp(ctx, pa)
        rot = _rotation_between(lk["peg_axis"], -lk["socket_axis"])
        rv = Rotation.from_matrix(rot).as_rotvec()
        ang = float(np.degrees(np.linalg.norm(rv)))
        rot = Rotation.from_rotvec(rv * min(rot_gain, max_step_deg / max(ang, 1e-9))).as_matrix() if ang > 0.2 \
            else np.eye(3)
        tip = lk["tip"]
        rel = tip - lk["mouth"]
        across = rel - (rel @ lk["socket_axis"]) * lk["socket_axis"]
        along = (rel @ lk["socket_axis"] - standoff_m) * lk["socket_axis"]
        shift = -gain * across - along
        if np.linalg.norm(shift) > max_step_m:
            shift *= max_step_m / np.linalg.norm(shift)
        want = cur.copy()                                # where the hand should come to rest
        want[:3, :3] = rot @ cur[:3, :3]
        want[:3, 3] = rot @ (cur[:3, 3] - tip) + tip + shift
        # the servo rests off its command by a steady offset: command = want + (last command - reached)
        last = _commanded_pose(ctx, cmd, pa)
        aim = want.copy()
        aim[:3, 3] = want[:3, 3] + (last[:3, 3] - cur[:3, 3])
        aim[:3, :3] = (last[:3, :3] @ cur[:3, :3].T) @ want[:3, :3]
        wp, info = _plan(ctx, cmd, "linear", pa, _pose(aim), move_speed_mps, 6)
        if not wp:
            looks[-1]["move"] = f"no line: {info}"
            break
        steps += run_both(ctx, cmd, {pa: wp})
        cmd["pose"][pa] = _pose(aim)
        steps += wait_still(ctx, cmd)
    final_m = _tcp(ctx, pa)
    final = _pose(final_m)
    tip_in_tcp = (final_m[:3, :3].T @ (lk["tip"] - final_m[:3, 3])).tolist() if lk.get("ok") else []
    log.info("align", extra={"data": {"rounds": rounds, "converged": converged, "looks": looks, "steps": steps}})
    if not lk.get("ok"):
        return {"route": "not_aligned", "converged": False, "rounds": rounds, "sideways_mm": 0.0, "height_mm": 0.0,
                "standoff_mm": 0.0, "tilt_deg": 0.0, "hole_world": [], "hole_axis_world": [], "tip_world": [],
                "peg_axis_world": [], "final_pose": final, "command": _export(cmd), "tip_in_tcp": tip_in_tcp,
                "looks": looks, "steps": steps, "evidence": f"no look: {lk.get('why')}"}
    route = "aligned" if converged else "not_aligned"
    ev = (f"{rounds} look(s); last look sideways {lk['sideways'] * 1000:.1f} mm, height "
          f"{lk['height'] * 1000:.1f} mm, stand-off {lk['standoff'] * 1000:.1f} mm, tilt {lk['tilt_deg']:.1f} deg")
    return {"route": route, "converged": converged, "rounds": rounds, "sideways_mm": lk["sideways"] * 1000,
            "height_mm": lk["height"] * 1000, "standoff_mm": lk["standoff"] * 1000, "tilt_deg": lk["tilt_deg"],
            "hole_world": [float(v) for v in lk["mouth"]], "hole_axis_world": [float(v) for v in -lk["socket_axis"]],
            "tip_world": [float(v) for v in lk["tip"]], "peg_axis_world": [float(v) for v in lk["peg_axis"]],
            "final_pose": final, "command": _export(cmd), "tip_in_tcp": tip_in_tcp, "looks": looks, "steps": steps,
            "evidence": ev}
