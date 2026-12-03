"""Re-measure how the dangling scissors hang, from the wrist camera, and re-target the insertion.

The pinch is a hinge with some friction, so the scissors hang at a tilt about
the jaw line that depends on how the hand moved. From the wrist camera at the
pre-insertion pose the scissors are segmented (Grounding-DINO box, SAM3 mask),
back-projected through calibrated depth, and a plane is fitted to them; its
normal gives the tilt about the jaw axis. The free bow's offset from the jaw
contact (known from the overhead perception before the grasp) is turned by
that tilt, and the pre / insert / lower TCP poses are recomputed from the live
TCP so the bow's aperture is centred on the perceived shank line, slightly
high so the shank's upturned nose clears the top of the aperture.
"""
import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext

log = logging.getLogger(__name__)


class Output(TypedDict):
    pre_pose: dict[str, Any]
    insert_pose: dict[str, Any]
    lower_pose: dict[str, Any]
    tilt_deg: float
    plane_points: int


def _R(q):
    from scipy.spatial.transform import Rotation
    return Rotation.from_quat([q["x"], q["y"], q["z"], q["w"]]).as_matrix()


def _aa(a, t):
    from scipy.spatial.transform import Rotation
    return Rotation.from_rotvec(np.asarray(a) * t).as_matrix()


def _v(d):
    return np.array([float(d["x"]), float(d["y"]), float(d["z"])])


def _camera(cameras, name):
    if isinstance(cameras, dict):
        cameras = list(cameras.values())
    for cam in cameras:
        if cam.get("name") == name:
            return cam
    raise ValueError(f"no camera named {name!r}")


def run(ctx: NodeContext, cameras: Any, bow_rel: dict, jaw_axis: dict, contact_depth_m: float,
        shaft_tip: dict, fixture_axis: dict, camera_name: str = "eye_in_hand_left", shank_drop_m: float = 0.003,
        aim_up_m: float = 0.008, pre_m: float = 0.05, insert_m: float = 0.016, lower_m: float = 0.016,
        max_tilt_deg: float = 60.0) -> Output:
    ee = ctx.tool("robot.get_ee_pose")["pose"]
    p = _v(ee["position"]); Rh = _R(ee["rotation"]); a = Rh[:, 2]
    c = p + float(contact_depth_m) * a
    rel0 = _v(bow_rel)
    jaw = _v(jaw_axis); jaw /= np.linalg.norm(jaw)
    cam = _camera(cameras, camera_name)
    rgb = np.asarray(cam["rgb"]); H, W = rgb.shape[:2]
    dets = ctx.tool("grounding-dino.detect", image=rgb, query="scissors", box_threshold=0.2, text_threshold=0.2)["detections"]
    pts = []
    dets = sorted(dets, key=lambda d: -float(d.get("score", 0.0)))
    for d in dets[:2]:
        b = d["box"]
        if (float(b["x2"]) - float(b["x1"])) * (float(b["y2"]) - float(b["y1"])) > 0.6 * H * W:
            continue
        seg = ctx.tool("sam3.segment_box", image=rgb, box=b)
        if not seg["masks"]:
            continue
        m = np.asarray(seg["masks"][0]).astype(np.uint8)
        q = ctx.tool("geometry.mask_to_world_points", mask=m, depth=cam["depth"], intrinsics=cam["intrinsics"],
                     camera_pose=cam["pose"])["points"]
        q = np.asarray(q["points"] if isinstance(q, dict) else q, dtype=float).reshape(-1, 3)
        q = q[np.isfinite(q).all(1)]
        q = q[np.linalg.norm(q - c, axis=1) < 0.09]
        if len(q) > 50:
            pts.append(q)
            break
    tilt = 0.0
    n_pts = 0
    if pts:
        P = np.concatenate(pts); n_pts = len(P)
        if n_pts > 150:
            cen = np.median(P, 0)
            _, _, vt = np.linalg.svd(P - cen, full_matrices=False)
            n = vt[2]
            for _ in range(3):  # refit on plane inliers (drop the fingers / stray depth)
                keep = np.abs((P - cen) @ n) < 0.008
                if keep.sum() < 150:
                    break
                cen = np.median(P[keep], 0)
                _, _, vt = np.linalg.svd(P[keep] - cen, full_matrices=False)
                n = vt[2]
            # vertical-hang face normal in this model: the bow offset has no component along it
            n0 = np.cross(jaw, [0.0, 0.0, 1.0]); n0 /= np.linalg.norm(n0)
            if np.dot(n, n0) < 0:
                n = -n
            n_p = n - np.dot(n, jaw) * jaw; n_p /= np.linalg.norm(n_p)
            tilt = float(np.arctan2(np.dot(np.cross(n0, n_p), jaw), np.dot(n0, n_p)))
            if abs(np.degrees(tilt)) > max_tilt_deg:
                raise RuntimeError(f"implausible measured tilt {np.degrees(tilt):.0f} deg from {n_pts} points")
    rel = _aa(jaw, tilt) @ rel0
    bow = c + rel
    u = _v(fixture_axis); u[2] = 0.0; u /= np.linalg.norm(u)
    tip = _v(shaft_tip); shank_z = float(shaft_tip["z"]) - shank_drop_m

    def tcp(s, dz):
        target = tip - s * u; target[2] = shank_z + dz
        return p + (target - bow)

    rot = dict(ee["rotation"])
    mk = lambda q: {"position": {"x": float(q[0]), "y": float(q[1]), "z": float(q[2])}, "rotation": rot}  # noqa: E731
    pre, ins, low = tcp(-pre_m, aim_up_m), tcp(insert_m, aim_up_m), tcp(insert_m, aim_up_m - lower_m)
    log.info("register", extra={"data": {"tilt_deg": float(np.degrees(tilt)), "points": n_pts, "bow": bow.round(4).tolist(),
                                         "shift_mm": ((pre - p) * 1000).round(1).tolist()}})
    return {"pre_pose": mk(pre), "insert_pose": mk(ins), "lower_pose": mk(low),
            "tilt_deg": float(np.degrees(tilt)), "plane_points": int(n_pts)}
