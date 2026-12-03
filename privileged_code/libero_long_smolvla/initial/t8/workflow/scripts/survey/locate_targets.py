"""Turn the survey view into pick and place targets for the two moka pots.

Everything comes from the scene camera's depth and colour:

- Each moka pot is one tall blob from ``perceive_by_height``. Its lid knob is
  the highest thing on it; the knob's top pixels give the pot's vertical axis
  (x, y) and the knob top height, which the grasp is built from.
- The stove's cook surface is found by its glowing red rings: red pixels at
  burner-plate height above the table. Their extent midpoint is the burner
  centre and their median height the plate top.
- Two place slots sit side by side across the burner along x (far and near
  from the robot), so both pots stand on the plate.

The pot nearer to the stove (smaller y) goes to the far slot first, so the
second carry never passes the hand over a pot that is already down.
"""

import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)


class Output(TypedDict):
    first_knob: dict[str, float]
    second_knob: dict[str, float]
    first_slot: dict[str, float]
    second_slot: dict[str, float]
    table_z: float
    pots: list
    burner: dict[str, Any]
    evidence: str


def _vec(v: Any) -> np.ndarray:
    if isinstance(v, dict):
        return np.array([v["x"], v["y"], v["z"]], dtype=np.float64)
    return np.asarray(v, dtype=np.float64).reshape(3)


def _v3(a: Any) -> dict[str, float]:
    return {"x": float(a[0]), "y": float(a[1]), "z": float(a[2])}


def _frame(observation: dict[str, Any], name: str) -> dict[str, Any] | None:
    cameras = (observation or {}).get("cameras") or []
    if isinstance(cameras, dict):
        cameras = list(cameras.values())
    return next((c for c in cameras if c.get("name") == name), None)


def _pixel_points(frame: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    depth = np.asarray(frame["depth"], dtype=np.float64)
    k = np.asarray(frame["intrinsics"], dtype=np.float64)
    h, w = depth.shape
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    valid = np.isfinite(depth) & (depth > 0)
    z = np.where(valid, depth, 0.0)
    cam = np.stack([(us - k[0, 2]) * z / k[0, 0], (vs - k[1, 2]) * z / k[1, 1], z], axis=-1)
    rot, pos = frame["pose"]["rotation"], frame["pose"]["position"]
    r = Rotation.from_quat([rot["x"], rot["y"], rot["z"], rot["w"]]).as_matrix()
    return cam @ r.T + np.array([pos["x"], pos["y"], pos["z"]]), valid


def run(
    ctx: NodeContext,
    observation: dict[str, Any],
    plane_point: Any,
    plane_normal: Any,
    candidates: list,
    camera_name: str = "agentview",
    pot_min_points: int = 400,
    knob_band_m: float = 0.010,
    pot_search_radius_m: float = 0.07,
    red_min_px: int = 150,
    plate_band_m: tuple = (0.012, 0.050),
    slot_dx_m: float = 0.045,
    slot_dy_m: float = 0.010,
) -> Output:
    cam = _frame(observation, camera_name)
    if cam is None:
        raise RuntimeError(f"no camera frame named {camera_name!r}")
    world, valid = _pixel_points(cam)
    p0, n = _vec(plane_point), _vec(plane_normal)
    n /= np.linalg.norm(n)
    height = np.where(valid, (world - p0) @ n, np.nan)
    table_z = float(p0[2])

    # --- pots: tall blobs, refined to their lid knob ---
    seeds = [c for c in (candidates or []) if int(c.get("n_points", 0)) >= pot_min_points]
    seeds.sort(key=lambda c: -int(c["n_points"]))
    pots = []
    for c in seeds[:2]:
        c_xy = np.array([c["center"]["x"], c["center"]["y"]])
        near = valid & (np.linalg.norm(world[..., :2] - c_xy, axis=-1) < pot_search_radius_m) & (height > 0.03)
        if near.sum() < 50:
            continue
        hs = height[near]
        top_h = float(np.percentile(hs, 99.5))
        knob = near & (height > top_h - knob_band_m)
        pts = world[knob]
        xy = np.median(pts[:, :2], axis=0)
        pots.append({
            "knob": _v3([xy[0], xy[1], table_z + top_h]),
            "knob_top_height_m": top_h,
            "knob_px": int(knob.sum()),
            "blob_points": int(c["n_points"]),
        })
    if len(pots) < 2:
        raise RuntimeError(
            f"found {len(pots)} moka pot(s) of 2 (blobs with >= {pot_min_points} px: {len(seeds)}; "
            f"candidates: {[(round(c['center']['x'], 3), round(c['center']['y'], 3), c['n_points']) for c in candidates or []]})"
        )

    # --- burner: glowing red rings at plate height ---
    rgb = np.asarray(cam["rgb"]).astype(np.int32)
    red = (rgb[..., 0] > 150) & (rgb[..., 1] < 90) & (rgb[..., 2] < 90)
    red &= valid & (height > plate_band_m[0]) & (height < plate_band_m[1])
    if int(red.sum()) < red_min_px:
        raise RuntimeError(f"burner rings not seen: {int(red.sum())} red px at plate height (< {red_min_px})")
    rp = world[red]
    lo, hi = np.percentile(rp[:, :2], 2, axis=0), np.percentile(rp[:, :2], 98, axis=0)
    bxy = 0.5 * (lo + hi)
    plate_h = float(np.median(height[red]))
    burner = {"center": _v3([bxy[0], bxy[1], table_z + plate_h]), "plate_height_m": plate_h,
              "ring_extent_m": _v3([hi[0] - lo[0], hi[1] - lo[1], 0.0]), "red_px": int(red.sum())}

    pots.sort(key=lambda p: p["knob"]["y"])          # nearer the stove first
    far = {"x": float(bxy[0] + slot_dx_m), "y": float(bxy[1] + slot_dy_m), "z": table_z + plate_h}
    near_slot = {"x": float(bxy[0] - slot_dx_m), "y": float(bxy[1] + slot_dy_m), "z": table_z + plate_h}
    ev = (f"pots knobs {[(round(p['knob']['x'], 3), round(p['knob']['y'], 3), round(p['knob']['z'], 3)) for p in pots]}; "
          f"burner {round(bxy[0], 3), round(bxy[1], 3)} plate h {plate_h * 1000:.0f} mm; table z {table_z:.4f}")
    log.info("targets", extra={"data": {"pots": pots, "burner": burner}})
    return {"first_knob": pots[0]["knob"], "second_knob": pots[1]["knob"], "first_slot": far,
            "second_slot": near_slot, "table_z": table_z, "pots": pots, "burner": burner, "evidence": ev}
