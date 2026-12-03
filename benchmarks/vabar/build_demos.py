#!/usr/bin/env python
"""Rendered VABAR episodes (render_offline.py npz) -> one robomimic-layout HDF5 (the ACT trainer's input).

    build_demos.py REC_DIR[,REC_DIR2] OUT.hdf5 --n 200 [--episodes-from A --episodes-to B]

Keeps successful episodes only (meta.success), in episode-id order, the first --n of them (each episode id once).
Per demo (10 Hz, one row per rendered frame at control step t = 0, 6, 12, ...):
  obs/<cam>_rgb [F,180,320,3] uint8, obs/state [F,14], actions [F,14] = joint_position target at step t+6
  (the last frame's label is the final target). attrs: episode, seed (= episode), steps (60 Hz), source file.
When the episode's tape (meta "source") was recorded with --capture-state, also (for the failure analysis):
  states [F, Q] = the simulator's joint_q (arms + free-object coordinates) at the frame steps (attr state_layout),
  step_index [F] = the GaP node running at that step (from spans.jsonl) into attr step_names (first-run order;
  "(no node)" outside every node; a node's k-th visit, k >= 2, is named "node#k").
Also executed_actions [F,14] (the joint target actually executed at the label's step: = actions unless collect.py
--action-noise / --perturb were on; read from the tape's perturb_executed.npz, perturb_hook.py) and perturbed [F] (a push
or object move acted during the frame's steps t+1..t+6). With --recovery JSON (collect.py, only when those flags are
on): attrs perturbations (JSON list of the pushes that fired) and action_noise per demo; env_args and OUT.hdf5.json gain
action_noise, perturb, perturb_share (+ perturbed_seeds in the summary).
Writes OUT.hdf5.json: which episodes were kept / skipped and why.
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vabar_common as C  # noqa: E402

NO_NODE = "(no node)"


def demo_steps(tape: Path, frame_steps: np.ndarray):
    """(states [F, Q], step_index [F], step_names) from a --capture-state tape, or None without one."""
    cap, spans = tape / "capture.npz", tape / "spans.jsonl"
    if not cap.is_file() or not spans.is_file():
        return None
    z = np.load(cap)
    row = {int(s): i for i, s in enumerate(z["step"])}
    states = np.stack([z["joint_q"][row[min(int(t), int(z["step"][-1]))]] for t in frame_steps]).astype(np.float32)
    rows = [json.loads(l) for l in spans.read_text().splitlines() if l.strip()]
    rows = [r for r in rows if r.get("node") and r.get("end_step") is not None]
    names = [NO_NODE]
    idx = np.zeros(len(frame_steps), dtype=np.int32)
    visits: dict[str, int] = {}
    last = None
    for r in sorted(rows, key=lambda r: r["start_step"]):
        node = r["node"]
        if node != last:   # a new visit of this node (consecutive spans of one node are one visit)
            visits[node] = visits.get(node, 0) + 1
            last = node
        # the failure analysis expects each step name once per run: a graph that loops (e.g. revisits its reset and
        # grasp nodes after hanging) gets one name per visit, "node#2" for the second, in first-run order
        name = node if visits[node] == 1 else f"{node}#{visits[node]}"
        if name not in names:
            names.append(name)
        idx[(frame_steps >= int(r["start_step"])) & (frame_steps < int(r["end_step"]))] = names.index(name)
    return states, idx, names


def executed_targets(tape: Path, targets: np.ndarray):
    """(executed [T+1, 14], pushed [T+1] bool, perturbations json, max |clean - recorded target|) from the tape's
    perturb_executed.npz, or None without one. Arm dims [0:6] and [7:13] replaced at the steps the hooks acted on."""
    f = tape / "perturb_executed.npz"
    if not f.is_file():
        return None
    z = np.load(f)
    ex, pushed = targets.copy(), np.zeros(len(targets), dtype=bool)
    step = z["step"].astype(int)
    ok = (step >= 0) & (step < len(targets))
    arm = [*range(0, 6), *range(7, 13)]
    ex[np.ix_(step[ok], arm)] = z["executed_arm"][ok]
    pushed[step[ok]] = z["perturbed"][ok]
    drift = float(np.abs(targets[np.ix_(step[ok], arm)] - z["clean_arm"][ok]).max()) if ok.any() else 0.0
    return ex, pushed, str(z["perturbations"]), drift


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("rec")
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--episodes-from", type=int, default=None)
    ap.add_argument("--episodes-to", type=int, default=None)
    ap.add_argument("--task", default="tool_hanging/scissors_level1")
    ap.add_argument("--compression", default="lzf", help="lzf, gzip or none")
    ap.add_argument("--source", default="", help="free text recorded in env_args (e.g. demonstrator id)")
    ap.add_argument("--recovery", default="", help="JSON {action_noise, perturb, perturb_share} (collect.py)")
    ap.add_argument("--episodes", default="", help="only these episode ids (comma-separated)")
    ap.add_argument("--check-record", action="store_true",
                    help="privileged code check --record: failed episodes too, groups data/ep_<episode> with attr success")
    args = ap.parse_args()
    args.compression = None if args.compression == "none" else args.compression
    recovery = json.loads(args.recovery) if args.recovery else None
    only = {int(x) for x in args.episodes.split(",") if x.strip()} or None
    files = []
    for d in args.rec.split(","):
        files += glob.glob(str(Path(d) / "ep*.npz"))
    by_ep: dict[int, list[str]] = {}
    for f in sorted(files):
        if f.endswith(".tmp.npz"):
            continue
        ep = int(Path(f).name[2:].split("_")[0])   # ep<id>_...: ids may exceed 7 digits (agent seed blocks)
        by_ep.setdefault(ep, []).append(f)
    kept, skipped = [], []
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out, "w") as h:
        data = h.create_group("data")
        total = 0
        for ep in sorted(by_ep):
            if args.episodes_from is not None and ep < args.episodes_from:
                continue
            if args.episodes_to is not None and ep > args.episodes_to:
                continue
            if len(kept) >= args.n:
                break
            if only is not None and ep not in only:
                continue
            f = by_ep[ep][0]
            z = np.load(f)
            meta = json.loads(str(z["meta"]))
            if not meta["success"] and not args.check_record:
                skipped.append({"episode": ep, "why": f"not success ({meta['close_kind']})"})
                continue
            targets, fs = z["targets"], z["frame_steps"]
            state_frames = z["state_frames"] if "state_frames" in z.files else z["state"][fs]
            T = len(targets) - 1
            labels = targets[np.minimum(fs + C.EVERY, T)]
            g = data.create_group(f"ep_{ep}" if args.check_record else f"demo_{len(kept)}")
            o = g.create_group("obs")
            for cam in C.CAMERAS:
                rgb = z[f"rgb_{cam}"]  # one chunk per frame: the trainer reads single frames at random
                o.create_dataset(f"{cam}_rgb", data=rgb, chunks=(1, *rgb.shape[1:]), compression=args.compression)
            o.create_dataset("state", data=state_frames.astype(np.float32))
            g.create_dataset("actions", data=labels.astype(np.float32))
            g.attrs.update({"episode": ep, "seed": ep, "steps": T, "num_samples": len(fs), "source": Path(f).name,
                            "success": bool(meta["success"])})
            tape = Path(meta.get("source", ""))
            xr = executed_targets(tape, targets) if meta.get("source") else None
            lab = np.minimum(fs + C.EVERY, T)
            if xr is not None:
                if xr[3] > 1e-6:
                    print(f"WARNING: episode {ep}: recorded targets differ from the hooks' clean targets by {xr[3]:.3g}",
                          file=sys.stderr)
                executed = xr[0][lab]
                pert = np.array([bool(xr[1][t + 1:min(t + C.EVERY, T) + 1].any()) for t in fs], dtype=bool)
            else:
                executed, pert = labels, np.zeros(len(fs), dtype=bool)
            g.create_dataset("executed_actions", data=executed.astype(np.float32))
            g.create_dataset("perturbed", data=pert)
            fired = bool(json.loads(xr[2])) if xr is not None else False
            if recovery is not None:
                g.attrs["perturbations"] = xr[2] if xr is not None else "[]"
                g.attrs["action_noise"] = float(recovery.get("action_noise", 0.0))
            ts = demo_steps(tape, fs) if meta.get("source") else None
            if ts is not None:
                g.create_dataset("states", data=ts[0])
                g.create_dataset("step_index", data=ts[1])
                g.attrs["step_names"] = json.dumps(ts[2])
                g.attrs["state_layout"] = "joint_q (arm coordinates, then each free object's x y z qx qy qz qw)"
            total += len(fs)
            kept.append({"episode": ep, "steps": T, "frames": int(len(fs))})
            if recovery is not None:
                kept[-1]["perturbed"] = fired
        data.attrs["total"] = total
        data.attrs["env_args"] = json.dumps({"env_name": args.task, "type": "vabar", "control_hz": 60,
                                             "every": C.EVERY, "cameras": list(C.CAMERAS), "source": args.source,
                                             **({"action_noise": recovery.get("action_noise", 0.0),
                                                 "perturb": recovery.get("perturb", []),
                                                 "perturb_share": recovery.get("perturb_share", 1.0)} if recovery else {})})
    summary = {"out": str(out), "kept": len(kept), "skipped": skipped, "episodes": kept,
               "frames": int(sum(k["frames"] for k in kept))}
    if recovery is not None:
        summary.update(action_noise=recovery.get("action_noise", 0.0), perturb=recovery.get("perturb", []),
                       perturb_share=recovery.get("perturb_share", 1.0),
                       perturbed_seeds=[k["episode"] for k in kept if k.get("perturbed")])
    Path(str(out) + ".json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "episodes"}, indent=1))
    if len(kept) < args.n:
        print(f"WARNING: only {len(kept)} successful episodes (wanted {args.n})", file=sys.stderr)


if __name__ == "__main__":
    main()
