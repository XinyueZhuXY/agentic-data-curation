"""Stereo depth sensor errors (RealSense D4xx/D405-like)."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from sim_adapters.perturb.base import Cameras, Frame, Perturbation, box_mean, rotation, smooth_field
from sim_adapters.perturb.registry import register


def edge_band(true: np.ndarray, jump_m: float, jump_frac: float, width_px: int) -> np.ndarray:
    """Pixels on a depth discontinuity (4-neighbour jump > max(jump_m, jump_frac * z)), dilated."""
    threshold = np.maximum(jump_m, jump_frac * true)
    band = np.zeros(true.shape, bool)
    dz_x = np.abs(np.diff(true, axis=1)) > threshold[:, 1:]
    dz_y = np.abs(np.diff(true, axis=0)) > threshold[1:, :]
    band[:, 1:] |= dz_x
    band[:, :-1] |= dz_x
    band[1:, :] |= dz_y
    band[:-1, :] |= dz_y
    for _ in range(int(width_px) - 1):
        grown = band.copy()
        grown[1:, :] |= band[:-1, :]
        grown[:-1, :] |= band[1:, :]
        grown[:, 1:] |= band[:, :-1]
        grown[:, :-1] |= band[:, 1:]
        band = grown
    return band


@register("depth_noise")
class DepthNoise(Perturbation):
    """Scale bias, z-squared noise, edge and speckle dropouts, a minimum range, per-surface extras.

    sigma(z) = noise_m_at_ref * (z / ref_z)^2. Invalid pixels read 0, as real drivers report.
    `min_range_m` = [low, high] draws each selected camera's near limit (`min_range_cameras`).
    `surfaces` = {label: {sigma_m, noise_scale, dropout, bias_m: [mean, sd], outliers, outlier_m: [lo, hi],
    outlier_px}} needs the backend's segmentation and the label's ids (e.g. "arm", "blade", "board");
    `noise_scale` multiplies sigma(z) there. `outliers` is the fraction of the surface's pixels that read grossly
    wrong, by U(lo, hi) metres either way, in clumps `outlier_px` across (default 6): what a specular metal surface
    does to a passive stereo sensor (measured on a brushed-aluminium case: a third of the pixels > 10 mm off).
    `cameras` limits it to some cameras (default all). `scale_per_camera` draws the scale bias per camera, from
    U(-scale_frac, +scale_frac) (default: one draw of exactly +-scale_frac for every camera).
    `corr_frac` of the noise variance is a spatially smooth field (features `corr_px` across, new every frame);
    the rest is per pixel. A passive stereo sensor's error is texture-driven and patchy, not white.
    """

    def __init__(self, scale_frac: float = 0.0, noise_m_at_ref: float = 0.0, ref_z: float = 1.0,
                 edge_px: int = 1, edge_jump_m: float = 0.01, edge_jump_frac: float = 0.03,
                 speckle: float = 0.0, min_range_m: Any = None, min_range_cameras: Any = "all",
                 surfaces: Mapping[str, Any] | None = None, cameras: Any = "all", scale_per_camera: bool = False,
                 corr_frac: float = 0.0, corr_px: float = 40.0):
        super().__init__(scale_frac=scale_frac, noise_m_at_ref=noise_m_at_ref, ref_z=ref_z, edge_px=edge_px,
                         edge_jump_m=edge_jump_m, edge_jump_frac=edge_jump_frac, speckle=speckle,
                         min_range_m=min_range_m, min_range_cameras=min_range_cameras,
                         surfaces=dict(surfaces or {}), cameras=cameras, scale_per_camera=bool(scale_per_camera),
                         corr_frac=float(corr_frac), corr_px=float(corr_px))
        self.needs = ("segmentation",) if surfaces else ()

    def draw(self, rng: np.random.Generator, cameras: Cameras) -> dict[str, Any]:
        p = self.params
        draw: dict[str, Any] = {"scale": 1.0 + p["scale_frac"] * (1 if rng.random() < 0.5 else -1)}
        if p["min_range_m"]:
            near = set(cameras.select(p["min_range_cameras"]))
            draw["min_range"] = {name: float(rng.uniform(*p["min_range_m"])) if name in near else 0.0
                                 for name in cameras.names}
        draw["bias"] = {label: float(rng.normal(*spec["bias_m"]))
                        for label, spec in p["surfaces"].items() if spec.get("bias_m")}
        selected = cameras.select(p["cameras"])
        if p["cameras"] != "all":
            draw["cameras"] = selected
        if p["scale_per_camera"]:
            draw["scales"] = {name: 1.0 + float(rng.uniform(-p["scale_frac"], p["scale_frac"])) for name in selected}
        return draw

    def depth(self, name: str, depth: np.ndarray, true: np.ndarray, frame: Frame,
              draw: Mapping[str, Any], rng: np.random.Generator) -> np.ndarray:
        p = self.params
        if "cameras" in draw and name not in draw["cameras"]:
            return depth
        z = true.astype(np.float64)
        scale = draw["scales"][name] if "scales" in draw else draw["scale"]
        sigma = p["noise_m_at_ref"] * (z / p["ref_z"]) ** 2
        if p["surfaces"]:
            if frame.segmentation is None or frame.segment_ids is None:
                raise RuntimeError("depth_noise surfaces need the backend's segmentation")
            masks = {label: np.isin(frame.segmentation, frame.segment_ids.get(label, [])) for label in p["surfaces"]}
            for label, spec in p["surfaces"].items():
                if spec.get("noise_scale"):
                    sigma = np.where(masks[label], sigma * spec["noise_scale"], sigma)
        if p["corr_frac"] > 0:
            noise = (np.sqrt(1 - p["corr_frac"]) * rng.normal(size=z.shape)
                     + np.sqrt(p["corr_frac"]) * smooth_field(rng, z.shape, p["corr_px"]))
        else:
            noise = rng.normal(size=z.shape)
        out = scale * depth.astype(np.float64) + noise * sigma
        drop = np.zeros(z.shape, bool)
        if p["surfaces"]:
            for label, spec in p["surfaces"].items():
                mask = masks[label]
                if spec.get("sigma_m"):
                    out[mask] += rng.normal(size=int(mask.sum())) * spec["sigma_m"]
                if spec.get("dropout"):
                    drop |= mask & (rng.random(z.shape) < spec["dropout"])
                if spec.get("outliers"):
                    from scipy.stats import norm
                    clump = smooth_field(rng, z.shape, float(spec.get("outlier_px", 6.0)))
                    bad = mask & (clump > norm.ppf(1.0 - float(spec["outliers"])))
                    lo, hi = spec.get("outlier_m", [0.01, 0.03])
                    sign = np.where(rng.random(z.shape) < 0.5, -1.0, 1.0)
                    out[bad] += (sign * rng.uniform(lo, hi, z.shape))[bad]
                if label in draw["bias"]:
                    out[mask] += draw["bias"][label]
        drop |= edge_band(z, p["edge_jump_m"], p["edge_jump_frac"], p["edge_px"])
        if p["speckle"]:
            drop |= rng.random(z.shape) < p["speckle"]
        near = (draw.get("min_range") or {}).get(name, 0.0)
        if near:
            drop |= (z < near) | (out < near)  # the sensor reports nothing that near
        out[drop] = 0.0
        return np.clip(out, 0.0, None).astype(np.float32)

    def summary(self, draw: Mapping[str, Any]) -> Any:
        out = {"scale": round(float(draw["scale"]), 5),
               "min_range_m": {k: round(v, 4) for k, v in (draw.get("min_range") or {}).items()},
               "surface_bias_m": {k: round(v, 5) for k, v in draw["bias"].items()}}
        if "scales" in draw:
            out["scale"] = {k: round(v, 5) for k, v in draw["scales"].items()}
        if "cameras" in draw:
            out["cameras"] = list(draw["cameras"])
        return out


@register("no_depth")
class NoDepth(Perturbation):
    """The selected cameras have no depth on the real cell (e.g. a stereo camera's second eye, or an RGB-only
    capture path): the policy gets their colour image only."""

    def __init__(self, cameras: Any):
        super().__init__(cameras=cameras)

    def draw(self, rng: np.random.Generator, cameras: Cameras) -> dict[str, Any]:
        return {name: True for name in cameras.select(self.params["cameras"])}

    def depth(self, name, depth, true, frame, draw, rng):
        return None if name in draw else depth

    def summary(self, draw: Mapping[str, Any]) -> Any:
        return sorted(draw)


@register("stereo_depth")
class StereoDepth(Perturbation):
    """Dense depth from a learned stereo model on a passive stereo pair (e.g. the ZED 2 + C-Fast-FoundationStereo),
    in the selected (reference-eye) camera's frame. Its errors are smooth and systematic, not speckle:

      calibration   per episode: depth scale 1 + U(+-scale_frac) (focal/baseline error) and a disparity offset
                    U(+-disp_bias_px) -> dz = z^2 * d / (focal_px * baseline_m) (grows with range squared);
      static field  per episode, fixed in the image: sigma field_m_at_ref * (z / ref_z)^2, features field_px across
                    (the model's texture-driven bias; it does not change frame to frame in a static scene);
      temporal      per frame: sigma temporal_m_at_ref * (z / ref_z)^2, smooth over temporal_px;
      distance law  the static and frame-to-frame terms grow as (z / ref_z) ** field_z_power / temporal_z_power
                    (default 2: disparity noise; a learned matcher can grow slower, e.g. the ZED X Mini NEURAL ~0.6 / ~1.1);
      fine field    optional second static field, `field_fine_m_at_ref` over `field_fine_px` (a matcher whose error has
                    a fine texture-driven part on top of the broad one, e.g. the ZED SDK's NEURAL depth);
      edges         the model interpolates across depth jumps: an `edge_px` band takes the local mean (flying pixels);
                    `edge_holes_px` > 0 instead leaves a band that wide at each jump empty (the ZED SDK's rims);
      holes         `holes` of the pixels read 0 (scattered); `occlusion_holes` empties what the other eye cannot see
                    (the strip at the image side and the shadow beside nearer objects; the other eye sits
                    `baseline_m` along +x, i.e. the reference is the left eye); of the shadow beside objects only a
                    fraction `shadow_empty_frac` (a number, or [lo, hi] drawn per episode) is left empty, in patches
                    (the rest gets depth, as the ZED SDK interpolates part of each shadow); `min_range_m` empties nearer
                    pixels; `edge_holes_frac` and `strip_empty_frac` (number or [lo, hi] per episode) leave only that
                    share of the edge rim / the off-image strip empty, in patches;
      surfaces      {label: {tilt_deg: [lo, hi]}}: a surface with stripes along the baseline (the ribbed lid) comes
                    out flat but tilted by U(tilt_deg) about the camera's x axis (the baseline), sign `tilt_sign`
                    (0 = random); {label: {bias_m: [mean, sd]}} as depth_noise.
    """

    def __init__(self, cameras: Any, focal_px: float, baseline_m: float, scale_frac: float = 0.0,
                 disp_bias_px: float = 0.0, field_m_at_ref: float = 0.0, field_px: float = 40.0,
                 temporal_m_at_ref: float = 0.0, temporal_px: float = 4.0, ref_z: float = 0.6, edge_px: int = 2,
                 edge_jump_m: float = 0.02, edge_jump_frac: float = 0.03, holes: float = 0.0,
                 surfaces: Mapping[str, Any] | None = None, field_fine_m_at_ref: float = 0.0,
                 field_fine_px: float = 8.0, edge_holes_px: int = 0, occlusion_holes: bool = False,
                 min_range_m: float = 0.0, shadow_empty_frac: Any = 1.0, edge_holes_frac: Any = 1.0,
                 strip_empty_frac: Any = 1.0, field_z_power: float = 2.0, temporal_z_power: float = 2.0):
        super().__init__(cameras=cameras, focal_px=float(focal_px), baseline_m=float(baseline_m),
                         scale_frac=float(scale_frac), disp_bias_px=float(disp_bias_px),
                         field_m_at_ref=float(field_m_at_ref), field_px=float(field_px),
                         temporal_m_at_ref=float(temporal_m_at_ref), temporal_px=float(temporal_px),
                         ref_z=float(ref_z), edge_px=int(edge_px), edge_jump_m=float(edge_jump_m),
                         edge_jump_frac=float(edge_jump_frac), holes=float(holes), surfaces=dict(surfaces or {}),
                         field_fine_m_at_ref=float(field_fine_m_at_ref), field_fine_px=float(field_fine_px),
                         edge_holes_px=int(edge_holes_px), occlusion_holes=bool(occlusion_holes),
                         min_range_m=float(min_range_m),
                         shadow_empty_frac=[float(v) for v in np.atleast_1d(shadow_empty_frac)],
                         edge_holes_frac=[float(v) for v in np.atleast_1d(edge_holes_frac)],
                         strip_empty_frac=[float(v) for v in np.atleast_1d(strip_empty_frac)],
                         field_z_power=float(field_z_power), temporal_z_power=float(temporal_z_power))
        self.needs = ("segmentation",) if surfaces else ()
        self._fields: dict[tuple, np.ndarray] = {}

    def draw(self, rng: np.random.Generator, cameras: Cameras) -> dict[str, Any]:
        p = self.params
        out = {}
        for name in cameras.select(p["cameras"]):
            tilt = {}
            for label, spec in p["surfaces"].items():
                if spec.get("tilt_deg"):
                    sign = spec.get("tilt_sign", 0) or (1 if rng.random() < 0.5 else -1)
                    tilt[label] = float(sign * rng.uniform(*spec["tilt_deg"]))
            frac = lambda key: float(rng.uniform(p[key][0], p[key][-1])) if len(p[key]) > 1 else p[key][0]
            out[name] = {"shadow_empty_frac": frac("shadow_empty_frac"), "edge_holes_frac": frac("edge_holes_frac"),
                         "strip_empty_frac": frac("strip_empty_frac"),
                         "scale": 1.0 + float(rng.uniform(-p["scale_frac"], p["scale_frac"])),
                         "disp_bias_px": float(rng.uniform(-p["disp_bias_px"], p["disp_bias_px"])),
                         "field_seed": int(rng.integers(2 ** 31)), "tilt_deg": tilt,
                         "bias": {label: float(rng.normal(*spec["bias_m"]))
                                  for label, spec in p["surfaces"].items() if spec.get("bias_m")}}
        return out

    def _field(self, d: Mapping[str, Any], shape: tuple[int, int], fine: bool = False) -> np.ndarray:
        key = (d["field_seed"], shape, fine)
        if key not in self._fields:
            if not any(k[:2] == key[:2] for k in self._fields):
                self._fields = {}                           # a new episode: drop the previous episode's fields
            seed, px = (d["field_seed"] + 1, self.params["field_fine_px"]) if fine else (d["field_seed"], self.params["field_px"])
            self._fields[key] = smooth_field(np.random.default_rng(seed), shape, px)
        return self._fields[key]

    def depth(self, name, depth, true, frame, draw, rng):
        if name not in draw or depth is None:
            return depth
        p, d = self.params, draw[name]
        z = true.astype(np.float64)
        valid = z > 0
        out = z.copy()
        if frame.segmentation is not None and frame.segment_ids is not None:
            K = np.asarray(frame.intrinsics, float)
            h, w = z.shape
            v, u = np.mgrid[0:h, 0:w]
            rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones((h, w))], -1)
            for label, angle in d["tilt_deg"].items():
                mask = np.isin(frame.segmentation, frame.segment_ids.get(label, [])) & valid
                if mask.sum() < 50:
                    continue
                P = rays[mask] * z[mask, None]
                c = P.mean(0)
                n = np.linalg.svd(P - c, full_matrices=False)[2][2]
                n2 = rotation(np.array([1.0, 0.0, 0.0]), np.radians(angle)) @ n
                denom = rays[mask] @ n2
                zt = (n2 @ c) / np.where(np.abs(denom) > 1e-6, denom, 1e-6)
                out[mask] = np.where(zt > 0, zt, z[mask])
            for label, bias in d["bias"].items():
                out[np.isin(frame.segmentation, frame.segment_ids.get(label, []))] += bias
        out = d["scale"] * out + out ** 2 * d["disp_bias_px"] / (p["focal_px"] * p["baseline_m"])
        rel = (z / p["ref_z"]) ** p["field_z_power"]
        if p["field_m_at_ref"]:
            out += self._field(d, z.shape) * p["field_m_at_ref"] * rel
        if p["field_fine_m_at_ref"]:
            out += self._field(d, z.shape, fine=True) * p["field_fine_m_at_ref"] * rel
        if p["temporal_m_at_ref"]:
            out += smooth_field(rng, z.shape, p["temporal_px"]) * p["temporal_m_at_ref"] * (z / p["ref_z"]) ** p["temporal_z_power"]
        if p["edge_px"]:
            band = edge_band(z, p["edge_jump_m"], p["edge_jump_frac"], p["edge_px"])
            if band.any():
                out[band] = box_mean(np.where(valid, out, 0.0), p["edge_px"] + 1)[band] / np.maximum(
                    box_mean(valid.astype(np.float64), p["edge_px"] + 1)[band], 1e-6)
        drop = ~valid
        def patchy(mask, share, salt):
            """`share` of `mask`, in ~12 px patches fixed for the episode (share >= 1: all of it)."""
            if share >= 1.0:
                return mask
            if share <= 0.0:
                return np.zeros_like(mask)
            f = smooth_field(np.random.default_rng(d["field_seed"] + salt), z.shape, 12.0)
            return mask & (f < np.quantile(f, share))
        if p["edge_holes_px"]:
            drop |= patchy(edge_band(z, p["edge_jump_m"], p["edge_jump_frac"], p["edge_holes_px"]),
                           d.get("edge_holes_frac", 1.0), 3)
        if p["min_range_m"]:
            drop |= valid & (z < p["min_range_m"])
        if p["occlusion_holes"] and frame.intrinsics is not None:
            fx = float(np.asarray(frame.intrinsics, float)[0, 0])
            unseen = unseen_by_other_eye(z, fx, p["baseline_m"])
            strip = (np.arange(z.shape[1])[None, :] - fx * p["baseline_m"] / np.where(valid, z, np.inf)) < 0
            drop |= patchy(strip, d.get("strip_empty_frac", 1.0), 4)               # off the other eye's image
            drop |= patchy(unseen & ~strip, d.get("shadow_empty_frac", 1.0), 2)    # hidden behind nearer surfaces
        if p["holes"]:
            drop |= rng.random(z.shape) < p["holes"]
        out[drop] = 0.0
        return np.clip(out, 0.0, None).astype(np.float32)

    def summary(self, draw: Mapping[str, Any]) -> Any:
        return {name: {"scale": round(d["scale"], 5), "disp_bias_px": round(d["disp_bias_px"], 3),
                       "tilt_deg": {k: round(v, 2) for k, v in d["tilt_deg"].items()},
                       "surface_bias_m": {k: round(v, 5) for k, v in d["bias"].items()}}
                for name, d in draw.items()}


def unseen_by_other_eye(true: np.ndarray, fx: float, baseline_m: float) -> np.ndarray:
    """Pixels of the left (reference) eye that the right eye, `baseline_m` along +x, cannot see: they fall off its
    image (the strip at the left side) or a nearer surface to their right covers them (the shadow beside objects).
    Rectified geometry: a pixel at column u with depth z appears at u - fx * b / z in the right image; it is hidden
    when some pixel to its right lands at or left of that column."""
    z = np.where(true > 0, true, np.inf)
    h, w = z.shape
    ur = np.arange(w)[None, :] - fx * baseline_m / z
    right_min = np.minimum.accumulate(ur[:, ::-1], axis=1)[:, ::-1]
    right_min = np.concatenate([right_min[:, 1:], np.full((h, 1), np.inf)], axis=1)
    return (ur < 0) | (ur >= right_min - 0.5)
