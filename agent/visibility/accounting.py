"""Pixel accounting of the visibility report: simulator-free (numpy, and cv2 for overlays).

A backend hands over, per recorded frame and policy camera, a label image (object index per pixel, -1 = background or
anything that is not a measured object) and, per object, the pixels it would cover with every other geometry removed
(`alone`). Everything here turns those into the report's numbers:

  visible_px   pixels of the object in the rendered scene, in policy-image pixels
  alone_px     pixels it would cover alone, in policy-image pixels
  hidden       1 - visible_px / alone_px (frames with alone_px >= 1): the share covered by anything else in the scene
  in_view      visible_px >= 1

Renders at another size than the policy image are converted by area: count x policy pixels / render pixels (the area
resize of policy frames preserves area).
"""
from __future__ import annotations

import numpy as np

SMALL_PX = 50            # an object is "small" below this many pixels (median)
MOSTLY_HIDDEN = 0.5      # "mostly hidden" above this share (median)
COLORS = [(230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48), (145, 30, 180),
          (70, 240, 240), (240, 50, 230), (210, 245, 60), (250, 190, 212)]


# ---------------------------------------------------------------- per frame
def counts(labels: np.ndarray, n_objects: int) -> np.ndarray:
    """Pixels per object (index 0..n-1) of a label image (-1 = none)."""
    lab = np.asarray(labels).astype(np.int64).ravel()
    return np.bincount(lab + 1, minlength=n_objects + 1)[1:n_objects + 1].astype(np.float64)


def scale(render_hw: tuple[int, int], policy_hw: tuple[int, int]) -> float:
    """Policy-image pixels per rendered pixel (area)."""
    return float(policy_hw[0] * policy_hw[1]) / float(render_hw[0] * render_hw[1])


def frame_numbers(labels: np.ndarray, alone: np.ndarray, policy_hw: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """(visible_px, alone_px) per object in policy-image pixels. A visible count above its alone count (rounding at
    silhouette edges) is clipped to it."""
    k = scale(labels.shape[:2], policy_hw)
    alone = np.asarray(alone, np.float64)
    vis = counts(labels, len(alone))
    vis = np.minimum(vis, np.where(alone > 0, alone, vis))
    return vis * k, alone * k


def policy_labels(labels: np.ndarray, n_objects: int, policy_hw: tuple[int, int]) -> np.ndarray:
    """The label image at the policy image size: each object's mask area-resized, kept where it covers > half a pixel."""
    h, w = policy_hw
    if labels.shape[:2] == (h, w):
        return labels.astype(np.int16)
    import cv2
    out = np.full((h, w), -1, np.int16)
    for g in range(n_objects):
        mk = cv2.resize((labels == g).astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
        out[mk > 0.5] = g
    return out


# ---------------------------------------------------------------- summaries
def q(x, p):
    return float(np.percentile(x, p)) if len(x) else float("nan")


def stats(vis: np.ndarray, alone: np.ndarray) -> dict:
    """vis, alone: [frames] of one camera x object (policy-image pixels); NaN frames (an episode whose scene does
    not hold the object) are left out."""
    vis, alone = np.asarray(vis, np.float64), np.asarray(alone, np.float64)
    ok = np.isfinite(vis) & np.isfinite(alone)
    vis, alone = vis[ok], alone[ok]
    seen = alone >= 1.0
    hid = 1.0 - vis[seen] / alone[seen]
    return {"n": int(len(vis)), "px_med": q(vis, 50), "px_p10": q(vis, 10), "px_p90": q(vis, 90),
            "hidden_med": q(hid, 50) if seen.any() else None,
            "in_view": float((vis >= 1.0).mean()) if len(vis) else 0.0,
            "in_frustum": float(seen.mean()) if len(vis) else 0.0}


def cell(s: dict) -> str:
    hid = "–" if s["hidden_med"] is None else f"{100 * s['hidden_med']:.0f}%"
    return f"{s['px_med']:.0f} ({s['px_p10']:.0f}–{s['px_p90']:.0f}) · {hid} · {100 * s['in_view']:.0f}%"


def segment_label(ep: dict, fi: int, t: int, buckets: int) -> str:
    """The segment a frame belongs to: its privileged code step (labelled episodes), else outcome | part of the run."""
    if ep.get("node") is not None:
        return ep["node"][fi]
    b = min(buckets - 1, int(buckets * t / max(1, ep["T"])))
    lo, hi = round(100 * b / buckets), round(100 * (b + 1) / buckets)
    outcome = "success" if ep.get("success") else "failure"
    return f"{outcome}|{ep.get('prefix', '')}{lo:02d}–{hi}%"


def summarize(eps: list[dict], cams: list[str], names: list[str], buckets: int = 10) -> tuple[dict, bool]:
    """segment -> {frames, episodes, objects: {object: {camera: stats}}}, segments in order; and whether the
    segments are privileged code steps (else parts of the run per outcome). eps: dicts with rows, T, node,
    success, vis / alone [frames, cams, objects] and optionally present [objects] (objects of a scene that does not hold
    them, e.g. another task's, are left out of segments where no episode holds them)."""
    labelled = all(e.get("node") is not None for e in eps)
    rows: dict[str, list] = {}
    order: list[str] = []
    for e in eps:
        for fi, t in enumerate(e["rows"]):
            label = segment_label(e if labelled else dict(e, node=None), fi, t, buckets)
            if label not in rows:
                rows[label] = []
                order.append(label)
            rows[label].append((e, fi))
    if not labelled:
        order.sort(key=lambda s: (s.split("|")[0] != "success", s.split("|")[1]))
    out = {}
    for label in order:
        items = rows[label]
        V = np.stack([e["vis"][fi] for e, fi in items])
        A = np.stack([e["alone"][fi] for e, fi in items])
        present = [any(e.get("present", [True] * len(names))[gi] for e, _ in items) for gi in range(len(names))]
        out[label] = {"frames": len(items), "episodes": len({e["key"] for e, _ in items}),
                      "objects": {n: {c: stats(V[:, ci, gi], A[:, ci, gi]) for ci, c in enumerate(cams)}
                                  for gi, n in enumerate(names) if present[gi]}}
    return out, labelled


def flags(summary: dict, names: list[str], cams: list[str], robot: list[bool]) -> list[str]:
    """Segments where a task object covers fewer than SMALL_PX pixels in every camera, or is more than half hidden in
    every camera where it lies in the field of view (medians)."""
    out = []
    for label, s in summary.items():
        for n, is_robot in zip(names, robot):
            if is_robot or n not in s["objects"]:
                continue
            st = s["objects"][n]
            small = all(st[c]["px_med"] < SMALL_PX for c in cams)
            hid = [st[c]["hidden_med"] for c in cams]
            mostly = any(h is not None for h in hid) and all(h is None or h > MOSTLY_HIDDEN for h in hid)
            what = []
            if small:
                what.append(f"< {SMALL_PX} px in every camera (medians "
                            + ", ".join(f"{c} {st[c]['px_med']:.0f}" for c in cams) + ")")
            if mostly:
                what.append("more than half hidden in every camera that sees it (medians "
                            + ", ".join(f"{c} {100 * h:.0f}%" for c, h in zip(cams, hid) if h is not None) + ")")
            if what:
                out.append(f"- **{label.replace('|', ', ')}** · {n}: " + "; ".join(what))
    return out


# ---------------------------------------------------------------- overlays
def overlay_png(path, frames: dict, labels: dict, cams: list[str], names: list[str], title: str) -> None:
    """Top row: the camera frames; bottom row: the object masks over them; a legend above."""
    import cv2
    top, bot = [], []
    for c in cams:
        img = np.ascontiguousarray(frames[c][..., :3]).astype(np.uint8)
        lab = labels[c]
        if lab.shape[:2] != img.shape[:2]:
            lab = cv2.resize(lab.astype(np.int16), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        k = -(-256 // img.shape[0])   # small policy images (e.g. 84 or 128 px) are enlarged, pixel for pixel
        if k > 1:
            img = cv2.resize(img, (img.shape[1] * k, img.shape[0] * k), interpolation=cv2.INTER_NEAREST)
            lab = cv2.resize(lab.astype(np.int16), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        over = img.astype(np.float32)
        for g in range(len(names)):
            mk = lab == g
            if mk.any():
                over[mk] = 0.5 * over[mk] + 0.5 * np.array(COLORS[g % len(COLORS)], np.float32)
        over = np.ascontiguousarray(over.astype(np.uint8))
        for g in range(len(names)):
            mk = (lab == g).astype(np.uint8)
            if mk.any():
                cnt, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(over, cnt, -1, tuple(int(x) for x in COLORS[g % len(COLORS)]), 1)
        top.append(img)
        bot.append(over)
    H = max(x.shape[0] for x in top)
    pad = lambda x: np.pad(x, ((0, H - x.shape[0]), (0, 4), (0, 0)), constant_values=255)
    grid = np.concatenate([np.concatenate([pad(x) for x in top], 1), np.concatenate([pad(x) for x in bot], 1)], 0)
    per_row = max(1, grid.shape[1] // 150)
    legend = np.full((22 + 16 * ((len(names) + per_row - 1) // per_row), grid.shape[1], 3), 255, np.uint8)
    cv2.putText(legend, title, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA)
    for g, n in enumerate(names):
        x, y = 4 + (g % per_row) * 150, 32 + 16 * (g // per_row)
        cv2.rectangle(legend, (x, y - 9), (x + 10, y + 1), tuple(int(v) for v in COLORS[g % len(COLORS)]), -1)
        cv2.putText(legend, n, (x + 14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), cv2.cvtColor(np.concatenate([legend, grid], 0), cv2.COLOR_RGB2BGR))
