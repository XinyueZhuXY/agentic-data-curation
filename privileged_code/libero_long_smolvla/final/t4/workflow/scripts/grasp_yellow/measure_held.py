"""After the lift, look at the held mug with the scene camera: is it up in the hand, and where is its base?

The cup hangs from the rim grasp in free air, so the scene camera sees its near side
against the table far below. Two readings of the depth points in a column around where the
cup's axis should now be (hand + the grasp-time offset):

- held: the band between the cup's old rim height and just below the fingertips. A lifted
  cup fills it; when the jaws came up empty it is clear air (the cup left behind ends below
  it, the fingers start above it). Too few points there -> ``missed``.
- base: the lowest points in the column (above the table): the cup's base, which the
  put-down uses instead of the foot height seen on the table (hard to see there).

The jaw opening is no evidence here: on a 5 mm wall this hand reads fully closed either way.
"""

import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from gap_core.types import Se3Pose, Vec3
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    tcp_above_base_m: float
    n_points: int
    evidence: str


def _world(frame: dict) -> np.ndarray:
    depth = np.asarray(frame["depth"], dtype=np.float64)
    k = np.asarray(frame["intrinsics"], dtype=np.float64)
    h, w = depth.shape
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    z = np.where(np.isfinite(depth) & (depth > 0.05), depth, np.nan)
    cam = np.stack([(us - k[0, 2]) * z / k[0, 0], (vs - k[1, 2]) * z / k[1, 1], z], axis=-1)
    r, p = frame["pose"]["rotation"], frame["pose"]["position"]
    rot = Rotation.from_quat([r["x"], r["y"], r["z"], r["w"]]).as_matrix()
    return cam @ rot.T + np.array([p["x"], p["y"], p["z"]])


def run(
    ctx: NodeContext,
    cameras: Any,
    grasp_pose: Se3Pose,
    mug_center: Vec3,
    mug_bottom_z: float,
    camera_name: str = "agentview",
    column_radius_m: float = 0.06,
    min_band_points: int = 300,
    below_pads_m: float = 0.03,
    above_table_m: float = 0.04,
) -> Output:
    cams = cameras if isinstance(cameras, list) else list(cameras.values())
    frame = next((c for c in cams if c.get("name") == camera_name), None)
    if frame is None:
        raise RuntimeError(f"no camera frame named {camera_name!r}")
    hand = ctx.tool("robot.get_ee_pose")["pose"]["position"]
    off = ctx.tool("robot.describe_arm").get("tcp_offset") or {}
    reach = float(np.linalg.norm([off.get("x", 0.0), off.get("y", 0.0), off.get("z", 0.0)]))
    gp = grasp_pose["position"]
    cx = float(hand["x"]) + float(mug_center["x"]) - float(gp["x"])
    cy = float(hand["y"]) + float(mug_center["y"]) - float(gp["y"])
    rise = float(hand["z"]) - float(gp["z"])
    pads_z = float(hand["z"]) - reach
    old_rim = float(mug_center["z"])
    pts = _world(frame).reshape(-1, 3)
    pts = pts[np.isfinite(pts[:, 2])]
    col = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) < column_radius_m
    band = col & (pts[:, 2] > old_rim + 0.01) & (pts[:, 2] < pads_z - below_pads_m)
    n = int(band.sum())
    nominal = float(gp["z"]) - float(mug_bottom_z)
    if n < min_band_points:
        log.info("held_check", extra={"data": {"band_points": n, "rise": rise, "route": "missed"}})
        return {"route": "missed", "tcp_above_base_m": nominal, "n_points": n,
                "evidence": f"only {n} points between the old rim and the fingertips after a {rise * 100:.0f} cm lift"}
    low = col & (pts[:, 2] > float(mug_bottom_z) + above_table_m) & (pts[:, 2] < pads_z)
    base = float(np.percentile(pts[low, 2], 0.5))
    tcp_above_base = float(hand["z"]) - base
    log.info("held_check", extra={"data": {"band_points": n, "rise": rise, "base_z": base,
                                           "tcp_above_base": tcp_above_base, "nominal": nominal}})
    return {"route": "held", "tcp_above_base_m": tcp_above_base, "n_points": n,
            "evidence": (f"{n} points below the fingertips; cup base {tcp_above_base * 100:.1f} cm below the hand "
                         f"(table view said {nominal * 100:.1f})")}
