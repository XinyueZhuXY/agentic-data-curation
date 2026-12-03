"""YAM arm kinematics from SimScale's own robot USD (yamlab/robot/yam/arm/yam.usd), numpy only.

SimScale ships no URDF; the chain below is the USD's PhysX joints (localPos0/localRot0 on the parent body,
localPos1/localRot1 on the child body, revolute / prismatic about the joint frame's X axis):
    T_child = T_parent @ T(p0, r0) @ Rx(q) | Tx(q) @ inv(T(p1, r1))
Quaternions wxyz. Joint limits are the USD's (degrees in the file). The arm root body `arm` sits at the arm's base pose
(configs/robot/yam.yaml arms.<side>: position, quaternion). FK is checked against the simulator's link poses by the
backend probe (max error reported there).
"""
from __future__ import annotations

import numpy as np

# (parent, child, type, p0, r0(wxyz), p1, r1(wxyz))
CHAIN = [
    ("arm", "link_1", "rev", (0, 0, 0.0631), (0.50000006, 0.50000006, -0.50000006, 0.50000006), (0, 0, 0), (0.7071069, 0, -0.7071069, 0)),
    ("link_1", "link_2", "rev", (0.000025000005, -0.020000005, 0.04090003), (0.7071069, 0.7071069, 0, 0), (0, 0, 0), (0.7071069, 0, -0.7071069, 0)),
    ("link_2", "link_3", "rev", (0.264, 0, 0), (0, 0.7071069, 0, -0.7071069), (0, 0, 0), (0.7071069, 0, -0.7071069, 0)),
    ("link_3", "link_4", "rev", (-0.245, -0.060000002, 7.450581e-9), (0.7071069, 0, -0.7071069, 0), (0, 0, 0), (0.7071069, 0, -0.7071069, 0)),
    ("link_4", "link_5", "rev", (-0.074, -0.039500043, 0.00002503395), (0.7071069, 0, 0, 0.7071069), (0, 0, 0), (0.7071069, 0, -0.7071069, 0)),
    ("link_5", "link_6", "rev", (7.450581e-9, 0.03530001, 0.039499998), (0.5000001, -0.5000001, -0.5000001, 0.5000001), (0, 0, 0), (0.70710695, 0, -0.70710695, 0)),
]
FINGERS = {  # link_6 -> finger (prismatic along joint X), q in [-0.0475 (open), 0 (closed)]
    "left_finger": ((-0.04506001, 0.024000034, 0.054560035), (0, 0, 0, -1.0000004), (0, 0, 0), (0.70710707, 0, -0.70710707, 0)),
    "right_finger": ((0.04506001, -0.023999989, 0.05456002), (0.70710695, -0.70710695, 0, 0), (0, 0, 0), (0.70710695, 0, -0.70710695, 0)),
}
# finger pad keypoints in the finger link frame (configs/robot/yam.yaml fingers.*.keypoints[0] = tip)
FINGER_TIP = {"left_finger": (-0.088, 0.025, -0.045), "right_finger": (-0.025, -0.088, -0.045)}
LIMITS = np.radians([[-149.99977, 175.00021], [0.0, 209.9999], [0.0, 209.9999], [-90.0002, 90.0002],
                     [-90.0002, 90.0002], [-120.00027, 120.00027]])
FINGER_OPEN, FINGER_CLOSED = -0.0475, 0.0
BASES = {"left": ((0.2525, 0.305, 0.76), (1.0, 0.0, 0.0, 0.0)), "right": ((0.2525, -0.305, 0.76), (1.0, 0.0, 0.0, 0.0))}


def quat_to_mat(q) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    n = np.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def mat_to_quat(R) -> np.ndarray:
    R = np.asarray(R, float)
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    q = np.asarray(q)
    return q if q[0] >= 0 else -q


def tf(p, q) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = quat_to_mat(q)
    T[:3, 3] = p
    return T


def _rx(a) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    T = np.eye(4)
    T[1:3, 1:3] = [[c, -s], [s, c]]
    return T


def _tx(d) -> np.ndarray:
    T = np.eye(4)
    T[0, 3] = d
    return T


_J = [(tf(p0, r0), np.linalg.inv(tf(p1, r1))) for _, _, _, p0, r0, p1, r1 in CHAIN]
_F = {k: (tf(p0, r0), np.linalg.inv(tf(p1, r1))) for k, (p0, r0, p1, r1) in FINGERS.items()}


def fk_links(q6, base=np.eye(4)) -> list[np.ndarray]:
    """World poses (4x4) of link_1..link_6 for joint angles q6 and the arm root pose `base`."""
    T = np.asarray(base, float)
    out = []
    for (A, B), q in zip(_J, q6):
        T = T @ A @ _rx(q) @ B
        out.append(T)
    return out


def fk(q6, base=np.eye(4)) -> np.ndarray:
    return fk_links(q6, base)[-1]


def finger_tip_offset(finger_q: float = FINGER_OPEN) -> np.ndarray:
    """Midpoint of the two finger tips in the link_6 frame (the tool centre point at a given finger opening)."""
    tips = []
    for k, (A, B) in _F.items():
        T = A @ _tx(finger_q) @ B
        tips.append((T @ np.r_[FINGER_TIP[k], 1.0])[:3])
    return np.mean(tips, 0)


def pose_error(T, Tg) -> np.ndarray:
    dp = Tg[:3, 3] - T[:3, 3]
    Re = Tg[:3, :3] @ T[:3, :3].T
    ang = np.arccos(np.clip((np.trace(Re) - 1) / 2, -1, 1))
    if ang < 1e-9:
        w = np.zeros(3)
    else:
        w = ang / (2 * np.sin(ang)) * np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]])
    return np.r_[dp, w]


def jacobian(q6, base=np.eye(4), tcp=np.zeros(3)) -> np.ndarray:
    """Geometric 6x6 Jacobian of the tool point (tcp in link_6 frame) for the chain (all joints about local X)."""
    Ts = fk_links(q6, base)
    p_e = (Ts[-1] @ np.r_[tcp, 1.0])[:3]
    J = np.zeros((6, 6))
    T = np.asarray(base, float)
    for i, ((A, _B), q) in enumerate(zip(_J, q6)):
        Tj = T @ A                      # joint frame (before rotation); axis = its X
        z = Tj[:3, 0]
        J[:3, i] = np.cross(z, p_e - Tj[:3, 3])
        J[3:, i] = z
        T = Ts[i]
    return J


def ik(target: np.ndarray, seed, base=np.eye(4), tcp=np.zeros(3), iters: int = 200, tol_p: float = 1e-4,
       tol_r: float = 1e-3, restarts: int = 8, rng=None):
    """Damped least squares IK for the tool pose `target` (4x4 world; tcp = tool point in link_6 frame), joint limits
    clamped. Tries the seed, then random restarts; returns (q, ok, pos_err, rot_err)."""
    rng = rng or np.random.default_rng(0)
    off = tf(tcp, (1, 0, 0, 0))
    best = None
    seeds = [np.asarray(seed, float)] + [rng.uniform(LIMITS[:, 0], LIMITS[:, 1]) for _ in range(restarts)]
    for s in seeds:
        q = np.clip(s, LIMITS[:, 0], LIMITS[:, 1])
        lam = 0.05
        for _ in range(iters):
            T = fk(q, base) @ off
            e = pose_error(T, target)
            pe, re = np.linalg.norm(e[:3]), np.linalg.norm(e[3:])
            if pe < tol_p and re < tol_r:
                break
            J = jacobian(q, base, tcp)
            dq = J.T @ np.linalg.solve(J @ J.T + lam ** 2 * np.eye(6), e)
            n = np.abs(dq).max()
            if n > 0.3:
                dq *= 0.3 / n
            q = np.clip(q + dq, LIMITS[:, 0], LIMITS[:, 1])
        T = fk(q, base) @ off
        e = pose_error(T, target)
        pe, re = float(np.linalg.norm(e[:3])), float(np.linalg.norm(e[3:]))
        cand = (q, pe < 2e-3 and re < 0.03, pe, re)
        if best is None or (cand[1] and not best[1]) or (cand[1] == best[1] and pe + 0.1 * re < best[2] + 0.1 * best[3]):
            best = cand
        if cand[1] and np.abs(q - np.asarray(seed)).max() < 1.5:
            return cand
    return best
