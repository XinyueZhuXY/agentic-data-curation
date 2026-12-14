"""Poses and rotations for the GaP connectors of this package.

A pose is a 4x4 numpy array (metres, world frame unless said otherwise). `to_se3` / `from_se3` convert to and from GaP's
Se3Pose dict ({"position": {x, y, z}, "rotation": {w, x, y, z}})."""
from __future__ import annotations

import numpy as np


def pose(pos, mat):
    T = np.eye(4)
    T[:3, :3] = np.asarray(mat, float).reshape(3, 3)
    T[:3, 3] = pos
    return T


def mat_to_axisangle(R):
    angle = np.arccos(np.clip((np.trace(R) - 1) / 2, -1.0, 1.0))
    if angle < 1e-8:
        return np.zeros(3)
    if np.pi - angle < 1e-5:
        _, v = np.linalg.eigh((R + np.eye(3)) / 2)
        return v[:, -1] * angle
    return angle / (2 * np.sin(angle)) * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])


def axisangle_to_mat(aa):
    angle = np.linalg.norm(aa)
    if angle < 1e-9:
        return np.eye(3)
    k = np.asarray(aa) / angle
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def rot_error(A, B):
    """Angle (rad) between two rotation matrices."""
    return float(np.linalg.norm(mat_to_axisangle(A @ B.T)))


def pose_error(T, target):
    """(position error m, rotation error rad) of pose T to a target pose."""
    return float(np.linalg.norm(target[:3, 3] - T[:3, 3])), rot_error(target[:3, :3], T[:3, :3])


def translate(T, d):
    """A copy of pose T moved by the world vector d."""
    out = np.array(T, float).copy()
    out[:3, 3] += np.asarray(d, float)
    return out


def rotate_about(T, axis, angle, point):
    """Pose T rotated by `angle` about the world line through `point` along `axis`."""
    R = axisangle_to_mat(np.asarray(axis, float) / max(1e-12, np.linalg.norm(axis)) * angle)
    point = np.asarray(point, float)
    return pose(R @ (T[:3, 3] - point) + point, R @ T[:3, :3])


def step_toward(cur, goal, max_pos, max_rot):
    """The pose at most max_pos (m) and max_rot (rad) from `cur` on the way to `goal`."""
    d = goal[:3, 3] - cur[:3, 3]
    n = np.linalg.norm(d)
    aa = mat_to_axisangle(goal[:3, :3] @ cur[:3, :3].T)
    m = np.linalg.norm(aa)
    return pose(cur[:3, 3] + (d if n <= max_pos else d * max_pos / n),
                axisangle_to_mat(aa if m <= max_rot else aa * max_rot / m) @ cur[:3, :3])


def tilt_deg(T):
    """Angle between a pose's z axis and world up (degrees)."""
    return float(np.degrees(np.arccos(np.clip(T[2, 2], -1.0, 1.0))))


def quat_wxyz(R):
    m = np.asarray(R, float)
    t = np.trace(m)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    q = np.array(q)
    q /= np.linalg.norm(q)
    return q if q[0] >= 0 else -q


def mat_from_wxyz(q):
    w, x, y, z = [float(v) for v in q]
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def xyz(v) -> dict:
    return {"x": float(v[0]), "y": float(v[1]), "z": float(v[2])}


def wxyz(R) -> dict:
    return dict(zip("wxyz", (float(v) for v in quat_wxyz(R))))


def to_se3(T) -> dict:
    T = np.asarray(T, float)
    return {"position": xyz(T[:3, 3]), "rotation": wxyz(T[:3, :3])}


def from_se3(p) -> np.ndarray:
    if "pose" in p and "position" not in p:
        p = p["pose"]
    return pose([p["position"][k] for k in "xyz"], mat_from_wxyz([p["rotation"][k] for k in "wxyz"]))


def vec(v) -> list:
    return [float(x) for x in np.asarray(v, float).reshape(-1)]
