#!/usr/bin/env python3
"""visibility -- how much of each task object the policy's cameras show: pixels, share hidden and in-view rate, over
recorded episodes. The agent starts it with `tools/fx visibility`; the controller runs it on the GPU machine.

    run.py --setting S --backend B --cams CAM:SIZE[,CAM:SIZE] (--data FILE | --eval DIR | --check FILE) --out DIR
           [--name NAME] [--seeds A,B,..] [--episodes 50] [--stride 5] [--max-frames 100] [--objects NAME=PART+PART,..]
           [--opt KEY=VALUE ...] [--buckets 10] [--overlays 3] [--workers 4]

Inputs: demos (a demo.hdf5 / demo_lowdim.hdf5, or the data folder holding one; every demo has the privileged code's
step at each moment, `step_index` / `step_names`), a recorded evaluation (its folder or rollouts/ folder of
*shard*.hdf5: no step labels; frames are grouped by part of the run and outcome) or a recorded code check
(check.hdf5: step labels and outcome).

Cameras: the policy's cameras and the size of its images (SIZE = N for NxN, or WxH), exactly as its training images
are rendered; for a low-dimensional policy, the benchmark's cameras. Per episode, the backend (backends/) rebuilds
the episode's scene the way the benchmark's own tools replay recorded states, writes every --stride-th recorded state
(at most --max-frames per episode, evenly spaced) into it and renders each camera with segmentation.

Per frame, camera and object: `visible_px` (pixels of the object in the policy image), `alone_px` (pixels it would
cover with every other geometry removed), `hidden` = 1 - visible_px / alone_px (frames with alone_px >= 1),
`in_view` = visible_px >= 1. Objects: the task's entities (agent/failure_analysis/tasks/<setting>/task.json) and the
robot (one object per arm); --objects replaces the task's entities (parts in the simulator's names).

Writes DIR/VISIBILITY.md (tables per privileged code step, or per part of the run and outcome), DIR/summary.json,
DIR/frames.csv.gz (one row per frame x camera x object) and DIR/overlays/*.png (object masks over the recorded policy
frames where the episode holds them, else over the rendered camera image).
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import gzip
import json
import multiprocessing as mp
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

AGENT = Path(__file__).resolve().parents[1]
CODE = AGENT.parent
if str(AGENT) not in sys.path:
    sys.path.insert(0, str(AGENT))

from visibility import accounting as acc  # noqa: E402


# ---------------------------------------------------------------- inputs
def parse_cams(spec: str) -> dict[str, tuple[int, int]]:
    """'agentview:224,robot0_eye_in_hand:224' / 'top:640x480' (W x H) -> {camera: (H, W)}"""
    out = {}
    for item in [x.strip() for x in (spec or "").split(",") if x.strip()]:
        cam, _, size = item.rpartition(":")
        if not cam:
            raise SystemExit(f"--cams {item!r}: expected CAMERA:SIZE")
        if "x" in size.lower():
            w, h = (int(v) for v in size.lower().split("x"))
        else:
            w = h = int(size)
        out[cam] = (h, w)
    if not out:
        raise SystemExit("--cams: no camera")
    return out


def _sort_key(k: str) -> int:
    return int(re.sub(r"\D", "", k) or 0)


class Source:
    """The recorded episodes of one source: dicts {key, file, group, seed, success, index, kind}."""

    def __init__(self, a):
        self.kind = "data" if a.data else "eval" if a.eval else "check"
        p = Path(a.data or a.eval or a.check)
        if self.kind == "data":
            if p.is_dir():
                p = next((p / n for n in ("demo.hdf5", "demo_lowdim.hdf5") if (p / n).exists()), None)
                if p is None:
                    raise SystemExit(f"--data {a.data}: no demo.hdf5 / demo_lowdim.hdf5")
            self.files = [p]
        elif self.kind == "eval":
            d = p / "rollouts" if (p / "rollouts").is_dir() else p
            self.files = sorted(d.glob("*shard*.hdf5")) if d.is_dir() else [p]
            if not self.files:
                raise SystemExit(f"--eval {a.eval}: no recorded runs (*shard*.hdf5)")
        else:
            self.files = [p]
        self.name = a.name or p.stem

    def sources(self) -> dict:
        """what the failure analysis's scenes read (sources.json)"""
        if self.kind == "eval":
            return {"demos": "", "runs": {"eval": [str(f) for f in self.files]}}
        return {"demos": str(self.files[0]), "runs": {}}

    def episodes(self) -> list[dict]:
        import h5py
        out = []
        for f in self.files:
            with h5py.File(f, "r") as h:
                g = h["data"] if "data" in h else h
                for k in sorted(g.keys(), key=_sort_key):
                    e = g[k]
                    if not isinstance(e, h5py.Group) or not ("states" in e or "obs" in e):
                        continue
                    at = dict(e.attrs)
                    succ = at.get("success")
                    out.append({"key": k, "file": str(f), "group": e.name, "kind": self.kind,
                                "seed": int(at.get("seed", _sort_key(k))), "index": _sort_key(k),
                                "success": None if succ is None or self.kind == "data" else bool(succ)})
        return out


def spread(xs: list, k: int) -> list:
    idx = np.unique(np.linspace(0, len(xs) - 1, k).round().astype(int)) if k > 0 and xs else []
    return [xs[i] for i in idx]


def select(eps: list[dict], kind: str, n: int) -> list[dict]:
    """At most n episodes, evenly spread; of policy runs and code checks, failed ones up to half."""
    if not n or len(eps) <= n:
        return eps
    if kind == "data":
        return spread(eps, n)
    bad = [e for e in eps if not e["success"]]
    good = [e for e in eps if e["success"]]
    nb = min(len(bad), max(n // 2, n - len(good)))
    keep = {e["key"] for e in spread(bad, nb) + spread(good, n - nb)}
    return [e for e in eps if e["key"] in keep]


def frame_key(group, cam: str, given: dict) -> str | None:
    """The recorded policy frames of a camera in an episode group, if any."""
    for k in ([given[cam]] if cam in given else []) + [f"obs/{cam}_image", f"obs/{cam}_rgb", f"obs/{cam}"]:
        if k in group and getattr(group[k], "ndim", 0) == 4:
            return k
    return None


# ---------------------------------------------------------------- worker
_W: dict = {}


def _init(args: dict) -> None:
    from visibility.backends import get
    from visibility.backends.base import Config
    work = Path(args["out"]) / "_work" / str(os.getpid())
    cfg = Config(code=args["code"], setting=args["setting"], cams={c: tuple(v) for c, v in args["cams"].items()},
                 objects=args["objects"], opts=args["opts"], sources=args["sources"], work=str(work))
    _W.update(args=args, backend=get(args["backend"])(cfg))


def episode(job: dict) -> dict:
    import h5py
    a, b = _W["args"], _W["backend"]
    t0 = time.time()
    T = b.open(job)
    prefix = getattr(b, "label_prefix", "")   # multi-task settings: the episode's task, before its step labels
    prefix = f"{prefix}: " if prefix else ""
    stride = max(a["stride"], -(-T // a["max_frames"])) if a["max_frames"] else a["stride"]
    rows = list(range(0, T, stride))
    names, parts, robot = b.objects()
    cams = list(a["cams"])
    G = len(names)
    vis = np.zeros((len(rows), len(cams), G), np.float32)
    alone = np.zeros((len(rows), len(cams), G), np.float32)
    want_ov = {rows[min(len(rows) - 1, int(f * len(rows)))] for f in job.get("overlay_at") or []}
    overlays = {}
    with contextlib.ExitStack() as stack:
        h = stack.enter_context(h5py.File(job["file"], "r"))
        e = h[job["group"]]
        node = None
        names_attr = next((json.loads(e.attrs[k]) for k in ("step_names", "node_names") if k in e.attrs), None)
        idx = next((np.asarray(e[k]) for k in ("step_index", "node_index") if k in e), None)
        if idx is not None:
            lab = lambda i: (names_attr[i] if names_attr and 0 <= i < len(names_attr) else f"step {i}" if i >= 0
                             else "(no step)")
            node = [prefix + lab(int(idx[min(t, len(idx) - 1)])) for t in rows]
        fkeys = {c: frame_key(e, c, a["frame_keys"]) for c in cams} if want_ov else {}
        fsrc = {c: e for c in cams}
        if want_ov and not all(fkeys.values()):   # an evaluation's frames kept beside its record (frames_*.hdf5)
            for ff in sorted(Path(job["file"]).parent.glob("frames_*.hdf5")):
                fh = stack.enter_context(h5py.File(ff, "r"))
                fg = fh["data"] if "data" in fh else fh
                if job["key"] in fg:
                    for c in cams:
                        k = frame_key(fg[job["key"]], c, a["frame_keys"]) if not fkeys[c] else None
                        if k:
                            fkeys[c], fsrc[c] = k, fg[job["key"]]
        for fi, t in enumerate(rows):
            r = b.render(t, rgb=t in want_ov)
            for ci, c in enumerate(cams):
                v, al = acc.frame_numbers(r[c]["labels"], r[c]["alone"], a["cams"][c])
                vis[fi, ci], alone[fi, ci] = v, al
            if t in want_ov:
                import cv2
                frames, labels = {}, {}
                for c in cams:
                    hw = tuple(a["cams"][c])
                    labels[c] = acc.policy_labels(r[c]["labels"], G, hw)
                    img = (np.asarray(fsrc[c][fkeys[c]][t]) if fkeys.get(c) and t < len(fsrc[c][fkeys[c]])
                           else r[c]["rgb"])
                    if img is None:
                        img = np.zeros(hw + (3,), np.uint8)
                    if img.shape[:2] != hw:
                        img = cv2.resize(img, (hw[1], hw[0]), interpolation=cv2.INTER_AREA)
                    frames[c] = img
                overlays[t] = {"frames": frames, "labels": labels,
                               "recorded": all(fkeys.get(c) for c in cams)}
    return {"key": job["key"], "seed": job["seed"], "success": job["success"], "T": T, "rows": rows, "node": node,
            "prefix": prefix,
            "names": names, "parts": parts, "robot": robot, "vis": vis, "alone": alone, "overlays": overlays,
            "missing": getattr(b, "missing", []), "seconds": time.time() - t0}


# ---------------------------------------------------------------- report
def write_md(path: Path, a, src: Source, eps, cams, hw, summary, labelled, overlay_files):
    names, robot = eps[0]["names"], eps[0]["robot"]
    L = [f"# Visibility: {a.name or src.name}", ""]
    ns = sum(bool(e["success"]) for e in eps)
    what = {"data": f"demos `{src.name}`: {len(eps)} demos",
            "eval": f"evaluation `{src.name}`: {len(eps)} recorded runs ({ns} successful, {len(eps) - ns} failed)",
            "check": f"code check `{src.name}`: {len(eps)} recorded episodes ({ns} successful, {len(eps) - ns} failed)"}[src.kind]
    nfr = sum(len(e["rows"]) for e in eps)
    L += [f"What each policy camera shows of each object, measured on {what}; every {a.stride} steps, at most "
          f"{a.max_frames} frames per episode, evenly spaced ({nfr} frames). Each episode's recorded states are "
          f"rendered in its own scene with the policy's cameras, as object masks.", ""]
    L += ["- **Cameras** (policy image size, W×H): " + ", ".join(f"{c} {hw[c][1]}×{hw[c][0]}" for c in cams)]
    first = {}
    for e in eps:   # each object's parts as the first episode that holds it names them
        for n, p, ok in zip(e["names"], e["parts"], e["present"]):
            if ok and n not in first:
                first[n] = p
    L += ["- **Objects**: " + "; ".join(f"{n} ({'robot: ' if r else ''}{', '.join(first.get(n, []))})"
                                      for n, r in zip(names, robot))]
    miss = sorted(set.intersection(*(set(e["missing"]) for e in eps)) - set(names))
    if miss:
        L += [f"- Task entities not in these episodes' scenes: {', '.join(miss)}"]
    L += ["- **px**: pixels of the object visible in the policy image, median (10th–90th percentile) over the frames; "
          "**hidden**: share of the object's own pixels covered by anything else in the scene (other objects, the robot, "
          "fixtures; 1 − visible / pixels it would cover alone; median over the frames where it lies in the camera's field of view); **in view**: frames "
          "with at least 1 visible pixel.",
          "- Each table cell: px · hidden · in view.", ""]
    L += ["## Flags", "",
          f"{'Steps' if labelled else 'Parts of the run'} where a task object covers fewer than {acc.SMALL_PX} pixels "
          f"in every camera, or is more than half hidden in every camera that sees it (medians).", ""]
    L += (acc.flags(summary, names, cams, robot) or ["none"]) + [""]
    if labelled:
        L += ["## Per privileged code step", ""]
        for label, s in summary.items():
            L += [f"### {label}  ({s['frames']} frames, {s['episodes']} episodes)", "",
                  "| object | " + " | ".join(cams) + " |", "|---|" + "---|" * len(cams)]
            L += [f"| {n} | " + " | ".join(acc.cell(s["objects"][n][c]) for c in cams) + " |" for n in names
                  if n in s["objects"]]
            L.append("")
    else:
        L += ["## Per part of the run", "",
              "Each run is split into equal parts of its own length; successful and failed runs separately.", ""]
        for outcome in ("success", "failure"):
            segs = [(k, v) for k, v in summary.items() if k.startswith(outcome + "|")]
            if not segs:
                continue
            L += [f"### {'Successful' if outcome == 'success' else 'Failed'} runs", "",
                  "| part | object | " + " | ".join(cams) + " |", "|---|---|" + "---|" * len(cams)]
            for k, v in segs:
                for i, n in enumerate(n for n in names if n in v["objects"]):
                    L.append(f"| {k.split('|')[1] if i == 0 else ''} | {n} | "
                             + " | ".join(acc.cell(v["objects"][n][c]) for c in cams) + " |")
            L.append("")
    if overlay_files:
        L += ["## Mask overlays", "",
              "Camera frames (top) and the object masks over them (bottom): " + ", ".join(f"`{f}`" for f in overlay_files), ""]
    L += ["## Files", "", "- `frames.csv.gz`: one row per frame, camera and object (visible_px, alone_px, hidden, in_view)",
          "- `summary.json`: the tables above as numbers", ""]
    path.write_text("\n".join(L), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--setting", required=True)
    p.add_argument("--backend", required=True)
    p.add_argument("--cams", required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--data")
    g.add_argument("--eval")
    g.add_argument("--check")
    p.add_argument("--out", required=True)
    p.add_argument("--name", default="")
    p.add_argument("--seeds", default="")
    p.add_argument("--episodes", type=int, default=50, help="at most this many episodes, evenly spread; of policy runs "
                   "and code checks, failed ones up to half (0 = all)")
    p.add_argument("--stride", type=int, default=5)
    p.add_argument("--max-frames", type=int, default=100, help="per episode: a longer one is sampled more sparsely (0 = no cap)")
    p.add_argument("--objects", default="")
    p.add_argument("--opt", action="append", default=[], help="backend option KEY=VALUE")
    p.add_argument("--frame-key", action="append", default=[], help="CAM=PATH: the recorded frames of a camera in an "
                   "episode (default obs/<cam>_image, obs/<cam>_rgb, obs/<cam>)")
    p.add_argument("--buckets", type=int, default=10)
    p.add_argument("--overlays", type=int, default=3)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--code", default=str(CODE))
    a = p.parse_args()
    t0 = time.time()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    hw = parse_cams(a.cams)
    cams = list(hw)
    src = Source(a)
    eps = src.episodes()
    if a.seeds:
        want = {int(s) for s in a.seeds.split(",") if s.strip()}
        eps = [e for e in eps if e["seed"] in want]
        if not eps:
            raise SystemExit(f"none of the seeds {sorted(want)} is in {src.kind} {src.name}")
    if not eps:
        raise SystemExit(f"no recorded episodes in {src.files}")
    eps = select(eps, src.kind, a.episodes)
    ov: dict[str, list[float]] = {}
    for i in range(min(a.overlays, 3 * len(eps))):   # the first episodes, at 30%, 60%, 85% of the episode
        ov.setdefault(eps[i % len(eps)]["key"], []).append((0.3, 0.6, 0.85)[i % 3])
    opts = dict(o.split("=", 1) for o in a.opt)
    args = {"code": a.code, "setting": a.setting, "backend": a.backend, "out": str(out), "cams": hw,
            "objects": a.objects, "opts": opts, "sources": src.sources(), "stride": max(1, a.stride),
            "max_frames": max(0, a.max_frames), "frame_keys": dict(x.split("=", 1) for x in a.frame_key)}
    jobs = [dict(e, overlay_at=ov.get(e["key"], [])) for e in eps]
    workers = max(1, min(a.workers, len(jobs)))
    print(f"visibility {a.name or src.name}: {len(jobs)} episodes of {src.kind} {src.name}, backend {a.backend}, "
          f"cameras {hw}, stride {a.stride}, {workers} workers", flush=True)
    res = []
    if workers == 1:
        _init(args)
        it = map(episode, jobs)
        for i, r in enumerate(it):
            res.append(r)
            print(f"  [{i + 1}/{len(jobs)}] {r['key']} seed {r['seed']}: {len(r['rows'])} frames, {r['seconds']:.1f} s", flush=True)
        _W["backend"].close()
    else:
        with mp.get_context("spawn").Pool(workers, initializer=_init, initargs=(args,)) as pool:
            for i, r in enumerate(pool.imap(episode, jobs)):
                res.append(r)
                print(f"  [{i + 1}/{len(jobs)}] {r['key']} seed {r['seed']}: {len(r['rows'])} frames, {r['seconds']:.1f} s", flush=True)
    # every episode must measure the same objects (a scene without one of them: NaN, left out of the statistics)
    names = list(dict.fromkeys(n for r in res for n in r["names"]))
    for r in res:
        r["present"] = [n in r["names"] for n in names]
        if r["names"] != names:
            ix = [r["names"].index(n) if n in r["names"] else -1 for n in names]
            for k in ("vis", "alone"):
                x = np.full(r[k].shape[:2] + (len(names),), np.nan, np.float32)
                for j, i in enumerate(ix):
                    if i >= 0:
                        x[:, :, j] = r[k][:, :, i]
                r[k] = x
            remap = np.array([names.index(n) for n in r["names"]] + [-1], np.int16)   # label -1 stays -1
            for o in r["overlays"].values():
                o["labels"] = {c: remap[lab] for c, lab in o["labels"].items()}
            pr = dict(zip(r["names"], zip(r["parts"], r["robot"])))
            r["parts"] = [pr.get(n, ([], False))[0] for n in names]
            r["robot"] = [pr.get(n, ([], n.endswith("arm") or n == "robot"))[1] for n in names]
            r["names"] = names
    with gzip.open(out / "frames.csv.gz", "wt", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["episode", "seed", "success", "t", "T", "step", "camera", "policy_h", "policy_w", "object",
                    "visible_px", "alone_px", "hidden", "in_view"])
        for r in res:
            for fi, t in enumerate(r["rows"]):
                for ci, c in enumerate(cams):
                    for gi, n in enumerate(names):
                        if not r["present"][gi]:
                            continue
                        v, al = float(r["vis"][fi, ci, gi]), float(r["alone"][fi, ci, gi])
                        w.writerow([r["key"], r["seed"], "" if r["success"] is None else int(r["success"]), t, r["T"],
                                    r["node"][fi] if r["node"] else "", c, hw[c][0], hw[c][1], n, f"{v:.2f}",
                                    f"{al:.2f}", f"{1 - v / al:.4f}" if al >= 1 else "", int(v >= 1)])
    summary, labelled = acc.summarize(res, cams, names, a.buckets)
    ov_files = []
    for r in res:
        for t, o in sorted(r["overlays"].items()):
            (out / "overlays").mkdir(exist_ok=True)
            node = r["node"][r["rows"].index(t)] if r["node"] else f"{100 * t / r['T']:.0f}% of the run"
            fn = f"overlays/{r['key']}_t{t}.png"
            src_txt = "recorded frames" if o["recorded"] else "rendered"
            acc.overlay_png(out / fn, o["frames"], o["labels"], cams, names,
                            f"{r['key']} (seed {r['seed']}) step {t} - {node} ({src_txt})")
            ov_files.append(fn)
    flg = acc.flags(summary, names, cams, res[0]["robot"])
    secs = time.time() - t0
    (out / "summary.json").write_text(json.dumps({
        "name": a.name or src.name, "source": {"kind": src.kind, "files": [str(f) for f in src.files]},
        "backend": a.backend, "episodes": [r["key"] for r in res], "stride": a.stride,
        "cameras": {c: {"policy_hw": list(hw[c])} for c in cams},
        "objects": {n: {"parts": next((p for r in res for m, p, ok in zip(r["names"], r["parts"], r["present"])
                                       if m == n and ok), []), "robot": rb} for n, rb in zip(names, res[0]["robot"])},
        "segments": summary, "flags": flg, "seconds": round(secs, 1)}, indent=1, ensure_ascii=False), encoding="utf-8")
    write_md(out / "VISIBILITY.md", a, src, res, cams, hw, summary, labelled, ov_files)
    import shutil
    shutil.rmtree(out / "_work", ignore_errors=True)
    print(f"wrote {out}/VISIBILITY.md ({secs:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
