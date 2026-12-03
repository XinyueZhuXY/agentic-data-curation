#!/usr/bin/env python3
"""Steps of the privileged code: where in the privileged code's behaviour each failure started, and how the privileged code ends it.

Task-agnostic. Everything task-specific comes from a small description file (``--describe``),
which is filled automatically from the recorded tracks when absent and saved next to the output so
a person can read or override it:

    {"objects": {"peg": {"up_axis": 2}},   # objects to follow (default: every object the privileged code holds)
     "surfaces": ["table", "hole_floor"], # what objects can rest on (from the tracks' *.supported.* flags)
     "joints": ["lid", "latch"],          # hinged / sliding parts (from the tracks' scalars/*.joint)
     "goal": "hole_floor"}                # where the main object ends up in successful demos

Demos are cut into steps wherever something visible changes: which object is held, what it
rests on, its pose (upright / tilted / lying), the gripper opening or closing, the hand moving or
still, a joint moving or still. A step is named "node › state" (node from the privileged code when the
demos record it). Steps that differ only in how they end are one step. For each failed policy run
(from attr.json) the state at its origin frame is matched to the nearest privileged code state in the same
stage; the policy's own last state is described with the same words.

  python -m <package>.steps --round <node_view dir> --task <node_view task.json> [--describe desc.json] --out steps.json
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os

import h5py
import numpy as np

SUSTAIN = 5          # a stage completes when its flag holds this many frames (as in attribution)
MIN_STEP = 4         # shorter pieces are merged into the previous step
PAUSE = 2 * MIN_STEP # a still piece shorter than this between two pieces of one motion is not a step
TILT_UPRIGHT, TILT_LYING = 25.0, 65.0   # degrees from the object's up axis to vertical
TIMER_SHARE, COMMON_SHARE = 0.8, 0.2
K = 5


# ---------------------------------------------------------------- loading
def load_eps(pattern: str) -> list[dict]:
    eps = []
    for fn in sorted(glob.glob(pattern)):
        with h5py.File(fn, "r") as f:
            for k in f:
                g = f[k]
                d = {"id": k, "seed": int(g.attrs.get("seed", -1)), "flags": g["stage_flags"][()].astype(bool)}
                t = g["tracks"]
                for grp in ("pos", "rot", "booleans", "scalars"):
                    if grp in t:
                        for kk in t[grp]:
                            d[f"{grp}/{kk}"] = t[grp][kk][()]
                eps.append(d)
    return eps


def short_names(names: list[str]) -> list[str]:
    """graph node names without their subgraph prefix ("pick.approach" -> "approach"), unless that would make two
    different nodes look the same (then the full name is kept)"""
    short = [n.split(".")[-1] for n in names]
    full = {}
    for n, sh in zip(names, short):
        full.setdefault(sh, set()).add(n)
    return [sh if len(full[sh]) == 1 else n for n, sh in zip(names, short)]


def load_nodes(demo_file: str) -> dict[int, list[str]]:
    """seed -> node name per step, when the demos record it (graph privileged code does)."""
    out = {}
    if not os.path.exists(demo_file):
        return out
    with h5py.File(demo_file, "r") as f:
        for k in f["data"]:
            g = f["data"][k]
            if ("node_index" in g and "node_names" in g.attrs) or ("step_index" in g and "step_names" in g.attrs):
                names = json.loads(g.attrs["node_names" if "node_names" in g.attrs else "step_names"])
                names = short_names(names)
                out[int(g.attrs["seed"])] = [names[i] for i in g["node_index" if "node_index" in g else "step_index"][()]]
    return out


# ---------------------------------------------------------------- task description (auto)
def auto_describe(demo_eps: list[dict]) -> dict:
    held = collections.Counter()
    objs = sorted({k.split("/")[1].split(".")[0] for k in demo_eps[0] if k.startswith("booleans/") and k.endswith(".held")})
    for ep in demo_eps:
        for o in objs:
            if ep[f"booleans/{o}.held"].any():
                held[o] += 1
    follow = [o for o, n in held.most_common() if n >= 0.1 * len(demo_eps)]
    # one entry per physical body: drop an object whose held frames almost always coincide with another's
    keep = []
    for o in follow:
        dup = False
        for k in keep:
            a = np.concatenate([ep[f"booleans/{o}.held"] for ep in demo_eps])
            b = np.concatenate([ep[f"booleans/{k}.held"] for ep in demo_eps])
            if a.sum() and (a & b).sum() / a.sum() > 0.9:
                dup = True
        if not dup:
            keep.append(o)
    surfaces = sorted({k.split(".supported.")[1] for k in demo_eps[0] if ".supported." in k})
    joints = sorted({k.split("/")[1][: -len(".joint")] for k in demo_eps[0] if k.startswith("scalars/") and k.endswith(".joint")})
    goal = None
    if keep:
        # main object = the followed object the privileged code moves farthest; listed first
        moved = {o: np.median([np.linalg.norm(ep[f"pos/{o}"][-1] - ep[f"pos/{o}"][0]) for ep in demo_eps]) for o in keep}
        keep.sort(key=lambda o: -moved[o])
        # goal = the tracked scene body nearest to where the main object ends up
        bodies = [k[4:] for k in demo_eps[0] if k.startswith("pos/") and k[4:] not in ("gripper", *held)]
        if bodies:
            d = {b: np.median([np.linalg.norm(ep[f"pos/{keep[0]}"][-1] - ep[f"pos/{b}"][-1]) for ep in demo_eps]) for b in bodies}
            goal = min(d, key=d.get)
    return {"objects": {o: {"up_axis": 2} for o in keep}, "surfaces": surfaces, "joints": joints, "goal": goal}


# ---------------------------------------------------------------- per-frame state
class Thresholds:
    def __init__(self, demo_eps, desc):
        sp = np.concatenate([speed(ep) for ep in demo_eps])
        self.still = float(np.percentile(sp, 20))
        gr = np.concatenate([np.abs(np.gradient(ep["scalars/gripper.opening"].astype(float))) for ep in demo_eps])
        self.grip = float(np.percentile(gr, 90))
        self.near = {}
        for o in desc["objects"]:
            d = []
            for ep in demo_eps:
                h = ep[f"booleans/{o}.held"]
                on = np.where(h[1:] & ~h[:-1])[0]
                d += [float(np.linalg.norm(ep["pos/gripper"][i] - ep[f"pos/{o}"][i])) for i in on]
            self.near[o] = 3.0 * float(np.median(d)) if d else 0.0
        self.joint = {}
        for j in desc["joints"]:
            dq = np.concatenate([np.abs(np.gradient(ep[f"scalars/{j}.joint"].astype(float))) for ep in demo_eps])
            self.joint[j] = max(1e-6, 0.25 * float(np.percentile(dq, 95)))


def smooth(x, n=5):
    return np.convolve(x, np.ones(n) / n, "same")


def speed(ep):
    return smooth(np.linalg.norm(np.gradient(ep["pos/gripper"].astype(float), axis=0), axis=1))


def frame_states(ep, desc, th) -> list[tuple]:
    """(object, held, rests_on, pose, hand, moving_joints) per frame. object = the held followed object,
    else the followed object the hand is near (within 3x the privileged code's grasp distance), else '' (hand empty
    and away from every followed object)."""
    T = len(ep["pos/gripper"])
    objs = list(desc["objects"])
    g = ep["pos/gripper"].astype(float)
    dist = np.stack([np.linalg.norm(g - ep[f"pos/{o}"].astype(float), axis=1) for o in objs], 1)
    held = np.stack([ep[f"booleans/{o}.held"] for o in objs], 1)
    act = np.where(held.any(1), held.argmax(1), dist.argmin(1))
    dop = smooth(np.gradient(ep["scalars/gripper.opening"].astype(float)))
    sp = speed(ep)
    moving_j = []
    for j in desc["joints"]:
        moving_j.append(smooth(np.abs(np.gradient(ep[f"scalars/{j}.joint"].astype(float)))) > th.joint[j])
    out = []
    for t in range(T):
        o = objs[act[t]]
        if not held[t, act[t]] and dist[t, act[t]] > th.near[o]:
            mj = tuple(j for j, m in zip(desc["joints"], moving_j) if m[t])
            hand = ("gripper opening" if dop[t] > th.grip else "gripper closing" if dop[t] < -th.grip
                    else "moving" if sp[t] > th.still else "still")
            out.append(("", False, "", "", hand, mj))
            continue
        rests = next((s for s in desc["surfaces"] if ep.get(f"booleans/{o}.supported.{s}") is not None
                      and ep[f"booleans/{o}.supported.{s}"][t]), "")
        ax = ep[f"rot/{o}"][t][:, desc["objects"][o]["up_axis"]]
        tilt = float(np.degrees(np.arccos(min(1.0, abs(ax[2])))))
        pose = "upright" if tilt < TILT_UPRIGHT else "lying" if tilt > TILT_LYING else "tilted"
        hand = ("gripper opening" if dop[t] > th.grip else "gripper closing" if dop[t] < -th.grip
                else "moving" if sp[t] > th.still else "still")
        mj = tuple(j for j, m in zip(desc["joints"], moving_j) if m[t])
        out.append((o, bool(held[t, act[t]]), rests, pose, hand, mj))
    return out


def relations(ep, desc):
    """object-to-object relations (what rests on what) and joint motion: outside cues a policy can see"""
    ks = sorted(k for k in ep if k.startswith("booleans/") and ".supported." in k)
    return np.stack([ep[k] for k in ks], 1) if ks else np.zeros((len(ep["pos/gripper"]), 0), bool)


def cut(states):
    segs, a = [], 0
    for t in range(1, len(states) + 1):
        if t == len(states) or states[t] != states[a]:
            segs.append([a, t, states[a]]); a = t
    merged = []
    for s in segs:
        if merged and s[1] - s[0] < MIN_STEP:
            merged[-1][1] = s[1]
        else:
            merged.append(s)
    # a short pause between two pieces of the same motion is part of that motion
    out = []
    for s in merged:
        if (len(out) >= 2 and s[2] == out[-2][2] and out[-1][2][4] == "still"
                and out[-1][2][:4] == s[2][:4] and out[-1][1] - out[-1][0] < PAUSE):
            out.pop(); out[-1][1] = s[1]
        else:
            out.append(s)
    return out


def end_event(cur, nxt):
    if nxt is None:
        return "task complete"
    o, h, r, p, hand, mj = cur
    o2, h2, r2, p2, hand2, mj2 = nxt
    if o2 != o:
        return f"reaches {o2}" if o2 else "moves away"
    if h2 != h:
        return f"grasps {o}" if h2 else "lets go"
    if r2 != r:
        return f"{o} touches {r2}" if r2 else f"{o} leaves {r}"
    if p2 != p:
        return f"{o} becomes {p2}"
    if mj2 != mj:
        s = set(mj2) - set(mj)
        return f"{sorted(s)[0]} starts moving" if s else f"{sorted(set(mj) - set(mj2))[0]} stops moving"
    if hand2 != hand:
        if hand2.startswith("gripper"):
            return hand2.replace("gripper ", "gripper starts ")
        return "hand stops" if hand2 == "still" else "hand starts moving"
    return "–"


DISCRETE = ("lets go", "grasps ", "gripper starts ")   # the privileged code's discrete actions
OWN_ACTIONS = ("lets go", "grasps ", "gripper starts ", "hand starts moving", "hand stops", "reaches ", "moves away")
VISIBLE = ("touches ", "leaves ", "becomes ", "starts moving", "stops moving")


def direction(ep, a, b):
    d = ep["pos/gripper"][b - 1].astype(float) - ep["pos/gripper"][a].astype(float)
    n = np.linalg.norm(d)
    if n < 1e-9:
        return "moving"
    return ("moving down" if d[2] < 0 else "moving up") if abs(d[2]) > 0.6 * n else "moving sideways"


def phrase(state, hand_text=None):
    o, h, r, p, hand, mj = state
    if not o:
        s = "hand empty"
    elif h:
        s = f"holding {o} ({p})" + (f", {o} on {r}" if r else "")
    else:
        s = f"hand at {o} ({p}" + (f", on {r}" if r else "") + ")"
    s += f", {hand_text or hand}"
    if mj:
        s += ", " + " and ".join(mj) + " moving"
    return s


def ended(ep, desc, th):
    """the main object's state at the run's last frame, in fixed words"""
    o = list(desc["objects"])[0]
    T = len(ep["pos/gripper"]) - 1
    rests = next((s for s in desc["surfaces"] if ep.get(f"booleans/{o}.supported.{s}") is not None
                  and ep[f"booleans/{o}.supported.{s}"][T]), "")
    ax = ep[f"rot/{o}"][T][:, desc["objects"][o]["up_axis"]]
    tilt = float(np.degrees(np.arccos(min(1.0, abs(ax[2])))))
    pose = "upright" if tilt < TILT_UPRIGHT else "lying" if tilt > TILT_LYING else "tilted"
    held = bool(ep[f"booleans/{o}.held"][T])
    hand = "hand still" if speed(ep)[-10:].mean() <= th.still else "hand moving"
    return f"{o} {pose}" + (f" on {rests}" if rests else "") + f", {'held' if held else 'not held'}, {hand}"


def done_at(flags):
    out, prev = {}, 0
    for k in range(flags.shape[1]):
        col, hit = flags[:, k], None
        for t in range(prev, len(col) - SUSTAIN + 1):
            if col[t:t + SUSTAIN].all():
                hit = t; break
        if hit is None:
            break
        out[k] = hit; prev = hit
    return out


def stage_index(T, done, n_stages):
    b = [done[k] for k in sorted(done)]
    return np.array([min(next((k for k, x in enumerate(b) if t <= x), len(b)), n_stages - 1) for t in range(T)])


def features(ep, desc):
    g = ep["pos/gripper"].astype(float)
    cols = [ep["scalars/gripper.opening"].astype(float)[:, None]]
    for o, spec in desc["objects"].items():
        cols += [g - ep[f"pos/{o}"].astype(float), ep[f"rot/{o}"][:, :, spec["up_axis"]].astype(float),
                 ep[f"booleans/{o}.held"].astype(float)[:, None]]
        if desc.get("goal") and f"pos/{desc['goal']}" in ep:
            cols.append(ep[f"pos/{o}"].astype(float) - ep[f"pos/{desc['goal']}"].astype(float))
    for j in desc["joints"]:
        cols.append(ep[f"scalars/{j}.joint"].astype(float)[:, None])
    return np.concatenate(cols, 1)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--describe")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    R = a.round
    stages = [s["id"] for s in json.load(open(a.task))["stages"]]
    demo_eps = load_eps(f"{R}/demo_tracks/*.hdf5")
    # an explicit description (person-written override) wins; otherwise fill it from the tracks and
    # save what was used, so it can be read and copied into an override
    desc = json.load(open(a.describe)) if a.describe else auto_describe(demo_eps)
    json.dump(desc, open(f"{os.path.dirname(os.path.abspath(a.out))}/task_describe.auto.json", "w"), indent=1)
    th = Thresholds(demo_eps, desc)
    nodes = load_nodes(f"{R}/demos/demo.hdf5")

    # ---- privileged code steps
    main_obj = list(desc["objects"])[0]
    inst = collections.defaultdict(list)       # step key -> list of instances (a step may span stages)
    TX, TKEY, TSTAGE = [], [], []
    for ep in demo_eps:
        st = stage_index(len(ep["flags"]), done_at(ep["flags"]), len(stages))
        start_of = {}
        for t in range(len(st)):
            start_of.setdefault(st[t], t)
        segs = cut(frame_states(ep, desc, th))
        sp_ep = speed(ep)
        R_ = ep["rot/gripper"].astype(float)
        c_ = np.clip((np.einsum("tij,tij->t", R_[:-1], R_[1:]) - 1) / 2, -1, 1)
        rs_ep = smooth(np.append(np.degrees(np.arccos(c_)), 0.0))       # wrist turning speed, deg per step
        rel = relations(ep, desc)
        nd = nodes.get(ep["seed"])
        keys = np.empty(len(st), object)
        for i, (s0, s1, state) in enumerate(segs):
            node = collections.Counter(nd[s0:min(s1, len(nd))]).most_common(1)[0][0] if nd and s0 < len(nd) else ""
            ident = (node,) + state[:4] + ("moving" if state[4] == "moving" else state[4], state[5])
            nxt0 = segs[i + 1][2] if i + 1 < len(segs) else None
            act = end_event(state, nxt0)
            key = ident + (act if act.startswith(DISCRETE) else "",)
            si = collections.Counter(st[s0:s1]).most_common(1)[0][0]
            stg = stages[si]
            nxt = segs[i + 1][2] if i + 1 < len(segs) else None
            end = end_event(state, nxt)
            quiet = (state[4] == "still" and (rel[s0:max(s0 + 1, s1 - MIN_STEP)] == rel[s0]).all()
                     and end.startswith(OWN_ACTIONS))
            inst[key].append({"demo": ep["id"], "stage": stg, "len": s1 - s0, "end": end, "quiet": bool(quiet),
                                     "start": s0 - start_of.get(si, 0),   # from the start of the step's own stage
                                     "dir": direction(ep, s0, s1) if state[4] == "moving" else None,
                                     "obj_end_z": float(ep[f"pos/{main_obj}"][s1 - 1][2]),
                                     "speed": float(np.median(sp_ep[s0:s1])), "turn": float(np.median(rs_ep[s0:s1]))})
            keys[s0:s1] = [key] * (s1 - s0)
        TX.append(features(ep, desc)); TKEY.append(keys); TSTAGE.append(st)
    TX = np.concatenate(TX); TKEY = np.concatenate(TKEY); TSTAGE = np.concatenate(TSTAGE)
    mu, sd = TX.mean(0), TX.std(0) + 1e-6
    TXn = (TX - mu) / sd
    n_demo = len(demo_eps)

    steps = {}
    for key, xs in inst.items():
        stg = collections.Counter(x["stage"] for x in xs).most_common(1)[0][0]
        demos = len({x["demo"] for x in xs})
        L = np.array([x["len"] for x in xs])
        ends = collections.Counter(x["end"] for x in xs if x["end"] != "–")
        dirs = collections.Counter(x["dir"] for x in xs if x["dir"])
        state = key[1:6] + (key[6],)
        hand_text = dirs.most_common(1)[0][0] if dirs else None
        name = (f"{key[0]} › " if key[0] else "") + phrase(state, hand_text) + (f" → {key[7]}" if key[7] else "")
        quiet = float(np.mean([x["quiet"] for x in xs]))
        ends_z = [x["obj_end_z"] for x in xs]
        steps[json.dumps(key)] = {
            "stage": stg, "name": name, "demos": demos, "share": demos / n_demo,
            "median_len": float(np.median(L)), "p10": float(np.percentile(L, 10)), "p90": float(np.percentile(L, 90)),
            "start": float(np.median([x["start"] for x in xs])),
            "ends": [[e, n / max(1, sum(ends.values()))] for e, n in ends.most_common(3)], "timer_like": bool(quiet >= TIMER_SHARE and demos >= COMMON_SHARE * n_demo),
            "quiet_share": quiet, "end_z": float(np.median(ends_z)),
            "hand_speed": float(np.median([x["speed"] for x in xs])),
            "turn_speed": float(np.median([x["turn"] for x in xs]))}

    # ---- failed policy runs
    attr = json.load(open(f"{R}/attr.json"))
    recs = {(r["group"], r["episode"]): r for r in attr["records"]}
    runs = {}
    for s in sorted({r["group"] for r in attr["records"]}):
        for ep in load_eps(f"{R}/rollouts/{s}/shard_*.hdf5"):
            r = recs.get((s, ep["id"]))
            if not r or r["success"] or not r.get("origin_stage"):
                continue
            X = (features(ep, desc) - mu) / sd
            f0 = (r.get("origin") or {}).get("frame")
            f0 = len(X) - 1 if f0 is None else min(int(f0), len(X) - 1)
            si = stages.index(r["origin_stage"])
            m = TSTAGE == si
            if not m.any():
                continue
            idx = np.argsort(np.linalg.norm(TXn[m] - X[f0], axis=1))[:K]
            near = collections.Counter(TKEY[m][idx]).most_common(1)[0]
            skey = json.dumps(near[0])
            sp = steps.get(skey, {})
            o = list(desc["objects"])[0]
            dz = float(ep[f"pos/{o}"][-1][2] - sp["end_z"]) if sp.get("end_z") is not None else None
            runs[f"{s}/{ep['id']}"] = {"origin_stage": r["origin_stage"], "origin_frame": f0, "step": skey,
                                       "agree": near[1] / K, "ended": ended(ep, desc, th), "dz_m": dz,
                                       "stopped_at": r.get("surfaced_stage")}
    moving = [x["speed"] for k, xs in inst.items() if k[5] == "moving" for x in xs]
    turning = [x["turn"] for xs in inst.values() for x in xs if x["turn"] > 0.05]
    out = {"version": "steps v1", "describe": desc, "demo_demos": n_demo,
           "moving_speed": float(np.median(moving)) if moving else None,
           "turning_speed": float(np.median(turning)) if turning else None,
           "thresholds": {"still_speed": th.still, "gripper_rate": th.grip, "joints": th.joint},
           "steps": steps, "runs": runs}
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"{len(steps)} privileged code steps, {len(runs)} failed runs labelled -> {a.out}")


if __name__ == "__main__":
    main()
