#!/usr/bin/env python
"""Recorded RoboSimStudio episodes (record.py npz) -> one robomimic-layout HDF5 that the ACT trainer reads.

    python -m benchmarks.robosimstudio.build_demos REC_DIR[,REC_DIR2] OUT.hdf5 --n 200 [--compression gzip]

Keeps successful episodes only (episode_results.jsonl success and the npz's last frame success), in seed order, the
first --n. Every recorded frame is kept. The policy sensor model (common.py) is applied here to the state and images.
Per demo (20 Hz):
  obs/<cam>_rgb [T,H,W,3] uint8 (zed_left, left_wrist, right_wrist at common.hw), obs/state [T,14], actions [T,14]
  (= the command applied at the next control step), states [T,21] (the task's three object world poses
  [x y z qx qy qz qw], analysis only), step_index [T] + attr step_names (the GaP node running at each frame, from the
  episode's GaP trace node_started timestamps against the step evidence wall times; "(no node)" outside every node,
  a node's k-th visit is "node#k"), executed_actions [T,14] (the command executed at that step: = actions unless
  noise or a push acted), perturbed [T], attrs seed, num_samples, source, perturbations (JSON), action_noise.
Writes OUT.hdf5.json with the kept and skipped episodes.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import h5py
import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmarks.robosimstudio import common as C  # noqa: E402


NO_NODE = "(no node)"


def node_steps(rec: Path, seed: int, steps: np.ndarray):
    """(step_index [T], step_names) for one recorded episode, or None without trace/evidence."""
    trace, ev = rec / "traces" / str(seed) / "dag_trace.json", rec / "evidence" / str(seed) / "steps.jsonl"
    if not trace.is_file() or not ev.is_file():
        return None
    wall = {}
    for line in ev.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            wall.setdefault(int(r["t"]), float(r["wall"]))
    events = json.loads(trace.read_text()).get("events", [])
    starts = sorted((e["timestamp"], e["node_name"]) for e in events if e.get("event_type") == "node_started")
    ends = {}
    for e in events:
        if e.get("event_type") == "node_finished":
            ends.setdefault(e["node_name"], []).append(e["timestamp"])
    names, idx, visits = [NO_NODE], np.zeros(len(steps), dtype=np.int32), {}
    labels = []
    for t0, node in starts:
        visits[node] = visits.get(node, 0) + 1
        name = node if visits[node] == 1 else f"{node}#{visits[node]}"
        fin = [t for t in ends.get(node, []) if t >= t0]
        labels.append((t0, min(fin) if fin else float("inf"), name))
    for i, k in enumerate(steps):
        w = wall.get(int(k))
        if w is None:
            continue
        cur = None
        for t0, t1, name in labels:
            if t0 <= w <= t1:
                cur = name
        if cur is not None:
            if cur not in names:
                names.append(cur)
            idx[i] = names.index(cur)
    return idx, names


def _prep(cand) -> dict:
    """Load one recorded episode; with gzip, deflate every image frame here (one HDF5 chunk per frame, level 1)."""
    import zlib

    seed, d, f, comp = cand
    z = np.load(f, allow_pickle=True)
    zl = "images_zlib" in z.files       # frames stored as zlib streams (record.py --zlib): copied as chunks as is
    if not bool(z["success"][-1]):
        return {"seed": seed, "skip": "npz last frame not success"}
    e = {"seed": seed, "T": len(z["state"]), "comp": comp, "source": f, "state": z["state"].astype(np.float32),
         "actions": z["actions"].astype(np.float32), "objects": z["objects"].astype(np.float32)}
    e["executed_actions"] = (z["executed_actions"] if "executed_actions" in z.files else z["actions"]).astype(np.float32)
    e["perturbed"] = (z["perturbed_actions"] if "perturbed_actions" in z.files else np.zeros(e["T"], bool)).astype(bool)
    e["perturbations"] = str(z["perturbations"]) if "perturbations" in z.files else "[]"
    imgs = {key: (list(z[key]) if zl else z[key]) for key in C.IMAGE_KEYS}
    if C.sensors_on():   # the policy sensor model (common.student_sensors), applied once, here
        steps = np.asarray(z["step"])
        if not np.array_equal(steps, np.arange(len(steps))):
            return {"seed": seed, "skip": "recorded steps are not 0..T-1 consecutive (the sensor model needs every step)"}
        sensors = C.student_sensors(seed)
        e["state"] = sensors.state_track(e["state"]).astype(np.float32)
        lagged = {key: [] for key in C.IMAGE_KEYS}
        for t in range(e["T"]):
            out = sensors.images({c: imgs[f"{c}_rgb"][t] for c in C.CAMERAS}, t)
            for c in C.CAMERAS:
                lagged[f"{c}_rgb"].append(out[c])
        imgs = {k: (list(v) if zl else np.stack(v)) for k, v in lagged.items()}   # the helpers lag whole frames (bytes too)
        logd = Path(f).parent.parent / "sensor_draws"
        logd.mkdir(exist_ok=True)
        sensors.write_log(str(logd / f"seed_{seed}.json"))
        e["sensors"] = C.SENSORS_SHA256
    for key in C.IMAGE_KEYS:
        if zl and comp == "gzip":
            e[key] = [bytes(b) for b in imgs[key]]
            continue
        if zl:
            imgs[key] = np.stack([np.frombuffer(zlib.decompress(b), np.uint8).reshape(*C.hw(key), 3) for b in imgs[key]])
        rgb = np.ascontiguousarray(imgs[key])
        e[key] = [zlib.compress(frame.tobytes(), 1) for frame in rgb] if comp == "gzip" else rgb
    ns = node_steps(Path(d), seed, z["step"])
    e["step_index"], e["step_names"] = (ns if ns is not None else (None, None))
    return e


def build(rec: str, out: str, n: int = 200, compression: str = "none", source: str = "",
          delete_sources: bool = False, recovery: dict | None = None) -> dict:
    """Write OUT (robomimic-layout HDF5) from the first n successful recorded episodes of REC_DIR[,..]; return the summary."""
    args = argparse.Namespace(rec=rec, out=out, n=n, compression=compression, source=source)
    comp = None if args.compression == "none" else args.compression
    eps: dict[int, tuple[Path, dict]] = {}
    for d in [x for x in args.rec.split(",") if x and Path(x).is_dir()]:
        d = Path(d)
        for line in (d / "episode_results.jsonl").read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                eps.setdefault(int(r["seed"]), (d, r))
    kept, skipped = [], []
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cands = []
    for seed in sorted(eps):
        d, r = eps[seed]
        f = d / "episodes" / f"seed_{seed}.npz"
        if not r.get("success"):
            skipped.append({"seed": seed, "why": f"not success ({r.get('termination_reason')}: {r.get('graph_error')})"})
        elif not f.is_file():
            skipped.append({"seed": seed, "why": "no npz"})
        else:
            cands.append((seed, str(d), str(f), comp))
    import multiprocessing as mp
    workers = int(os.environ.get("BUILD_WORKERS", "8"))
    h = h5py.File(out, "w")
    data = h.create_group("data")
    total = 0
    pos = 0
    while len(kept) < args.n and pos < len(cands):
        # each wave holds only as many candidates as still needed (+2): the pool is always drained, never terminated
        wave = cands[pos:pos + min(args.n - len(kept) + 2, 4 * workers)]   # bounded memory per wave
        pos += len(wave)
        with mp.get_context("fork").Pool(min(workers, len(wave))) as pool:
            results = list(pool.imap(_prep, wave, chunksize=1))
        for e in results:
            if len(kept) >= args.n:
                break
            seed = e["seed"]
            if e.get("skip"):
                skipped.append({"seed": seed, "why": e["skip"]})
                continue
            T = e["T"]
            g = data.create_group(f"demo_{len(kept)}")
            o = g.create_group("obs")
            for key in C.IMAGE_KEYS:
                shape = (T, *C.hw(key), 3)
                if e["comp"] == "gzip":
                    ds = o.create_dataset(key, shape=shape, dtype=np.uint8, chunks=(1, *C.hw(key), 3),
                                          compression="gzip", compression_opts=1)
                    for i, chunk in enumerate(e[key]):
                        ds.id.write_direct_chunk((i, 0, 0, 0), chunk)
                else:
                    if not e["comp"] and tuple(np.asarray(e[key]).shape[1:3]) != C.hw(key):
                        raise ValueError(f"{key}: recorded frames {np.asarray(e[key]).shape[1:3]} != {C.hw(key)}")
                    o.create_dataset(key, data=e[key], chunks=(1, *C.hw(key), 3), compression=e["comp"])
            o.create_dataset("state", data=e["state"])
            g.create_dataset("actions", data=e["actions"])
            g.create_dataset("executed_actions", data=e["executed_actions"])
            g.create_dataset("perturbed", data=e["perturbed"])
            g.create_dataset("states", data=e["objects"])
            if e.get("step_index") is not None:
                g.create_dataset("step_index", data=e["step_index"])
                g.attrs["step_names"] = json.dumps(e["step_names"])
            g.attrs.update({"seed": seed, "num_samples": T, "source": e["source"],
                            "student_sensors": e.get("sensors", "off"), "perturbations": e["perturbations"],
                            "action_noise": float((recovery or {}).get("action_noise", 0.0))})
            total += T
            kept.append({"seed": seed, "frames": T, "perturbed": bool(json.loads(e["perturbations"]))})
            if delete_sources:          # collects: free each recording as soon as its demo is written
                try:
                    os.remove(e["source"])
                except OSError:
                    pass
    data.attrs["total"] = total
    data.attrs["env_args"] = json.dumps({"env_name": C.ENV_NAME, "task": C.RSS_TASK,
                                         "objects": list(C.OBJECTS), "type": "rss", "control_hz": 20, "cameras": list(C.CAMERAS),
                                         "image_hw": {c: list(C.hw(c)) for c in C.CAMERAS}, "source": args.source,
                                         "student_sensors": C.SENSORS_SHA256 if C.sensors_on() else "off",
                                         **({"action_noise": recovery.get("action_noise", 0.0),
                                             "perturb": recovery.get("perturb", []),
                                             "perturb_share": recovery.get("perturb_share", 1.0)} if recovery else {})})
    h.close()
    summary = {"out": str(out), "kept": len(kept), "skipped": skipped, "episodes": kept,
               "frames": int(sum(k["frames"] for k in kept))}
    if recovery:
        summary.update(action_noise=recovery.get("action_noise", 0.0), perturb=recovery.get("perturb", []),
                       perturb_share=recovery.get("perturb_share", 1.0),
                       perturbed_seeds=[k["seed"] for k in kept if k["perturbed"]])
    Path(str(out) + ".json").write_text(json.dumps(summary, indent=1))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("rec")
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--compression", default="none", help="lzf, gzip or none")
    ap.add_argument("--source", default="")
    ap.add_argument("--task", default=None, help="task name (default: the selected task)")
    a = ap.parse_args()
    C.select(a.task or C.TASK)
    summary = build(a.rec, a.out, a.n, a.compression, a.source)
    print(json.dumps({k: v for k, v in summary.items() if k != "episodes"}, indent=1))
    if summary["kept"] < a.n:
        print(f"WARNING: only {summary['kept']} successful episodes (wanted {a.n})", file=sys.stderr)


if __name__ == "__main__":
    main()
