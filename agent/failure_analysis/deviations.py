"""Checks over whole stages, with optional contact observations inside them.

Every covered stage gets timing, path and privileged-code-state checks. Actual object contacts are
additional observations attached to that stage; they do not form a nested progress sequence.
"""
from __future__ import annotations

import numpy as np

from .interaction import offset_at, wrap90
from .progress import motion_stats
from .reference import P, group_of, roll_min


def detect(e, states, ctx):
    cfg = ctx.cfg
    vs = _state_and_contact(e, states, ctx)
    vs += _placement(e, states, ctx)
    vs += _progress(e, ctx)
    if cfg.motion_candidates:
        vs += _motion(e, ctx)
    return vs


def late_stages(e, ctx):
    """stage -> first overdue landmark, over the covered stages (used by detection and recovery)."""
    out = {}
    for s in ctx.stages:
        if ctx.stages.index(s) > len(e.done_at):
            break
        x = ctx.prog.late(e, s)
        if x:
            out[s] = x
    return out


def _state_and_contact(e, states, ctx):
    """State-support (kNN), terminal over-drive, non-completion and contact-pose candidates."""
    cfg, stages, models, task, jr = ctx.cfg, ctx.stages, ctx.models, ctx.task, ctx.joint_ranges
    readers, env = ctx.contact_readers, ctx.contact_env
    out = []
    for s in stages:
        m = models[s]
        d, ok = m.dist(e, task)
        if d is None:
            break
        rm = roll_min(d)
        a = e.done_at[stages[stages.index(s) - 1]] if stages.index(s) else 0
        end = e.done_at.get(s, e.T - 1)
        cands = []

        def object_state(kind, t):
            # only object-centred (not robot-pose) deviations count, and a held-object feature
            # only while the object is actually held
            top, _, _ = m.explain(e, task, t)
            obj = top.split("_in_gripper")[0] if top and "_in_gripper" in top else None
            held = bool(e.tracks_raw["booleans"].get(f"{obj}.held", np.zeros(e.T, bool))[min(t, e.T - 1)]) if obj else True
            if top is None or top.startswith("gripper") or not held:
                return
            cands.append((kind, group_of(top), int(t)))

        viol = np.where(rm > m.tau)[0]
        if len(viol) and (len(rm) < P or rm[-P:].min() > m.tau):
            object_state("persistent_state", a + int(viol[0]))
        if ok and d[-1] > m.tau_m:
            object_state("milestone", e.done_at[s])
        for name, v in e.tracks_raw["scalars"].items():
            if not name.endswith(".joint") or (s, name) not in jr:
                continue
            lo, hi = jr[(s, name)]
            pad = 0.05 * max(hi - lo, 0.05)
            o = np.where((v[a:end + 1] < lo - pad) | (v[a:end + 1] > hi + pad))[0]
            if len(o) >= P:
                cands.append(("object_continuation", name, a + int(o[0])))
        if s not in e.done_at:
            if cfg.legacy_stall:
                if (e.T - a) > 1.25 * m.max_dur:
                    cands.append(("stall", "-", int(a + 1.25 * m.max_dur)))
            else:
                tau = ctx.prog.tau.get(s, {}).get("total")
                if tau is not None and (e.T - a) > tau:
                    cands.append(("stall", "-", int(a + tau)))
        if s in env and states is not None:
            s0, s1 = e.stage_window(s)
            t, body = readers[s].contact("policy", e.seed, states, s0, s1)
            if t is not None:
                y, ti = readers[s].pose(states[t], body); E = env[s]
                dy, dt = abs(float(wrap90(y - E["yaw_median"]))), abs(ti - E["tilt_median"])
                if dy > E["tau_yaw"] or dt > E["tau_tilt"]:
                    cands.append(("contact_pose", "yaw" if dy / E["tau_yaw"] >= dt / E["tau_tilt"] else "tilt", int(t)))
        if cands:
            rec = ctx.knn_recovered(e, s) if cfg.report_legacy_fields else False
            for kind, feat, t in cands:
                if kind == "contact_pose" and env[s].get("behaviour"):
                    node, conf = env[s]["behaviour"], 1.0      # the privileged code behaviour that makes this contact
                else:
                    top, node, conf = m.explain(e, task, t)
                out.append({"stage": s, "kind": kind, "feature": feat, "key": f"{s}|{kind}|{feat}", "frame": int(t),
                            "node": node, "conf": round(conf, 2), "recovered": bool(rec)})
        if s not in e.done_at:
            break
    return sorted(out, key=lambda c: c["frame"])


def _placement(e, states, ctx):
    out = []
    for s, Pl in ctx.placement.items():
        if ctx.stages.index(s) > len(e.done_at) or states is None:
            continue
        a0, b0 = e.stage_window(s)
        t0 = Pl["reader"].first_contact("policy", e.seed, states, a0, b0, ctx.cfg.placement_stride)
        off = offset_at(e, Pl["pair"], t0)
        if off is not None and off > Pl["tau"]:
            out.append({"stage": s, "kind": "placement_offset", "feature": "lateral", "key": f"{s}|placement_offset|lateral",
                        "frame": int(t0), "node": None, "conf": 0.0, "recovered": False,
                        "detail": {"offset_mm": round(1000 * off, 2), "demo_tau_mm": round(1000 * Pl["tau"], 2),
                                   "demo_p50_mm": round(1000 * Pl["demo_p50"], 2)}})
    return out


def _progress(e, ctx):
    """Find stages whose total duration exceeds the privileged-code-derived stage envelope."""
    prog = ctx.prog
    out = []
    for s, x in late_stages(e, ctx).items():
        k, due, took = x
        prev = prog.phase_start(e, s, k)
        out.append({"stage": s, "kind": "delayed_progress", "feature": "complete", "key": f"{s}|delayed_progress|complete",
                    "frame": int(due), "node": None, "conf": 0.0, "recovered": False,
                    "detail": {"event": "stage", "check": "stage_duration", "demo_tau": round(prog.tau[s][k], 1),
                               "demo_p50": round(prog.demo_stats[s]["dt_p50"].get(k, 0), 1),
                               "policy": took, "interval_start": prev,
                               **motion_stats(e, prog.ent[s], prev if prev is not None else e.stage_window(s)[0], int(due))}})
    return out


def _motion(e, ctx):
    """Flag an unusually long or reversing path over the complete stage."""
    prog = ctx.prog
    out = []
    for s in ctx.stages:
        if ctx.stages.index(s) > len(e.done_at):
            break
        ev = prog.ends(e, s)["abs"]; start = ev["start"]
        end = ev["stage"] if ev["stage"] is not None else e.T - 1
        if start is None or end <= start:
            continue
        TI = prog.demo_stats[s]["interval"].get("stage", {}); le = motion_stats(e, prog.ent[s], start, end)
        if le["path_ratio"] is not None and TI.get("path_ratio_p98") is not None and (
                le["path_ratio"] > TI["path_ratio_p98"] or le["reversals"] > (TI.get("reversals_p98") or 1e9)):
            out.append({"stage": s, "kind": "wandering", "feature": "complete", "key": f"{s}|wandering|complete", "frame": int(end),
                        "node": None, "conf": 0.0, "recovered": False,
                        "detail": {"event": "stage", "check": "stage_path", "interval_start": start, **le,
                                   "demo_path_ratio_p98": TI["path_ratio_p98"],
                                   "demo_reversals_p98": TI.get("reversals_p98")}})
    return out
