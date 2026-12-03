"""Read-only simulator state (hybrid profile): exact object poses, used where camera perception is
not reliable enough (plate-in-hand vs the rack's gap; whether the plate went down)."""
import numpy as np

import plib


def pose(ctx, name: str):
    """4x4 world pose of a named object, or None."""
    try:
        r = ctx.tool("sim.get_object_pose", object_name=name)
    except Exception:
        return None
    p = (r or {}).get("pose")
    return plib.mat(p) if p else None


def bounds(ctx, name: str):
    """(min xyz, max xyz) world AABB, or None."""
    try:
        r = ctx.tool("sim.get_object_bounds", object_name=name)
    except Exception:
        return None
    r = r or {}
    for lo_k, hi_k in (("min", "max"), ("lower", "upper"), ("aabb_min", "aabb_max")):
        b = r.get("bounds", r)
        if isinstance(b, dict) and lo_k in b and hi_k in b:
            return plib.vec(b[lo_k]), plib.vec(b[hi_k])
    return None


def success(ctx) -> bool:
    try:
        r = ctx.tool("sim.check_success")
    except Exception:
        return False
    return bool((r or {}).get("success", False))


def gap_offset(plate_T, slot_base, d, up, rail_top_z, heights=(0.01, 0.035, 0.06)):
    """How far (m, along the rails d) the plate must move so that its mid-plane passes through the
    gap centre line (slot_base + t*up) at the given heights above the rail tops."""
    c = plate_T[:3, 3]
    n = plate_T[:3, 2]                       # the disc's normal
    nd = float(n @ d)
    if abs(nd) < 0.3:
        return None
    es = []
    for t in heights:
        q = slot_base + t * up
        es.append(float((q - c) @ n))
    return float(np.mean(es)) / nd


def rot_from_to(a, b):
    """Smallest rotation taking unit vector a onto unit vector b."""
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(a @ b)
    s = float(np.linalg.norm(v))
    if s < 1e-9:
        return np.eye(3)
    k = v / s
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    ang = np.arctan2(s, c)
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * (K @ K)


def hand_for_plate(T_tcp, plate_T, centre_target, normal_target):
    """Hand pose that puts the held plate's centre on `centre_target` and its normal along
    `normal_target` (either sign), moving the plate rigidly with the hand.
    Returns (T_new, centre error m, normal error deg) of the current plate vs. the target."""
    c = plate_T[:3, 3]
    n = plate_T[:3, 2]
    nt = np.asarray(normal_target, float)
    if n @ nt < 0:
        nt = -nt
    Rc = rot_from_to(n, nt)
    T_new = np.eye(4)
    T_new[:3, :3] = Rc @ T_tcp[:3, :3]
    T_new[:3, 3] = Rc @ (T_tcp[:3, 3] - c) + np.asarray(centre_target, float)
    err_c = float(np.linalg.norm(c - centre_target))
    err_n = float(np.degrees(np.arccos(np.clip(abs(n @ nt) / np.linalg.norm(n), -1, 1))))
    return T_new, err_c, err_n


def plate_correction(T_tcp, plate_T, centre_target, normal_target, d, up,
                     tol_along=0.0012, tol_deg=1.0, tol_cross=0.006, tol_up=0.008):
    """(T_new or None if already good, description).  Strict along the rails and on the face angle,
    loose across and in height (each arm move lands a few mm off, so only fix what matters)."""
    c = plate_T[:3, 3]
    e = c - np.asarray(centre_target, float)
    cross = np.cross(up, d)
    cross /= np.linalg.norm(cross)
    ea, ec_, eu = float(e @ d), float(e @ cross), float(e @ up)
    n = plate_T[:3, 2]
    nt = np.asarray(normal_target, float)
    ang = float(np.degrees(np.arccos(np.clip(abs(n @ nt) / (np.linalg.norm(n) * np.linalg.norm(nt)), -1, 1))))
    desc = f"along {ea * 1000:+.1f} cross {ec_ * 1000:+.1f} up {eu * 1000:+.1f} mm, face {ang:.1f} deg"
    if abs(ea) < tol_along and ang < tol_deg and abs(ec_) < tol_cross and abs(eu) < tol_up:
        return None, desc
    if ang < tol_deg and abs(ec_) < tol_cross and abs(eu) < tol_up:
        T_new = T_tcp.copy()
        T_new[:3, 3] -= ea * d
        return T_new, desc
    T_new, _, _ = hand_for_plate(T_tcp, plate_T, centre_target, normal_target)
    return T_new, desc


def wait_plate_still(ctx, max_steps: int = 16, tol_m: float = 0.0004, chunk: int = 2):
    """Step until the plate's pose stops changing (a plate swinging in the jaws reads several mm off)."""
    prev = pose(ctx, "plate")
    waited = 0
    while prev is not None and waited < max_steps:
        ctx.tool("robot.wait_steps", steps=int(chunk))
        waited += chunk
        cur = pose(ctx, "plate")
        if cur is None:
            break
        if np.linalg.norm(cur[:3, 3] - prev[:3, 3]) < tol_m:
            return cur, waited
        prev = cur
    return prev, waited
