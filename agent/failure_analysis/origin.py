"""Failure-origin selection: the earliest deviation that is neither benign nor recovered.

Two tests per deviation key (population statistics over all recorded runs), then earliest event:
  benign      the deviation is benign unless failed runs show it more often than successful runs,
              with confidence: the 95% lower bound of its odds ratio is >= cfg.benign_or.
  recovered   a deviation followed by a completed later stage is recovered unless, among runs that
              completed the next stage, it still raises the failure risk (95% lower bound of the
              risk ratio >= cfg.benign_or). In that case the problem was carried over.
  tier        task-semantic > state-support > non-completion; earliest frame wins.
  fallback    no deviation is left -> origin = the stage where the run stopped, marked uncertain.
With cfg.strict_origin False: benign = point odds ratio < cfg.benign_or,
recovered = any later stage completed.
"""
from __future__ import annotations

import math

from .deviations import late_stages
from .grounding import state_support_detail
from .config import FAMILY, SEMANTIC, STATE_SUPPORT, unit_of


def annotate(e, vs, ctx):
    """Per deviation: stage-based recovery, category and detail fields."""
    cfg, stages = ctx.cfg, ctx.stages
    late = late_stages(e, ctx)
    done_ok = {s for s in stages if s in e.done_at and (not cfg.recovery_on_time or s not in late)}
    for v in vs:
        s = v["stage"]; later = stages[stages.index(s) + 1:]
        if cfg.report_legacy_fields:
            v["knn_recovered"] = v.get("recovered", False)
        v["later_completed"] = any(s2 in done_ok for s2 in later)
        v["recovered"] = v["later_completed"]      # refined by recovery_calibration
        # stage-only attribution: no privileged-code-node grounding (the agent finds the code to change itself)
        v["node"], v["conf"] = None, 1.0
        v["interval"] = "stage"                    # stages have no inner phases
        v["family"] = FAMILY[v["kind"]]
        u = unit_of(v["kind"], v.get("feature"), v["interval"])
        if u:
            v.update(u)
            v["unit_name"] = s
            v["detector"] = {"delayed_progress": "timing", "wandering": "path",
                             "persistent_state": "state", "milestone": "state",
                             "contact_pose": "contact", "placement_offset": "contact",
                             "object_continuation": "state", "stall": "stall",
                             "unexpected_contact": "contact"}[v["kind"]]
            v["check_name"] = {"delayed_progress": "stage duration", "wandering": "stage path",
                               "persistent_state": "privileged-code-supported state", "milestone": "stage-end state",
                               "contact_pose": "first contact pose", "placement_offset": "first target-contact offset",
                               "object_continuation": "joint range", "stall": "stage completion",
                               "unexpected_contact": "robot contact the privileged code rarely makes"}[v["kind"]]
        if v["kind"] in STATE_SUPPORT:
            v["detail"] = state_support_detail(ctx.models[s], e, ctx.task, v["frame"])
    return sorted(vs, key=lambda v: v["frame"])


def _ratio_low(a, n_a, b, n_b, z, risk):
    """Point estimate and lower confidence bound of an odds ratio (risk=False) or risk ratio
    (risk=True) between group A (a events of n_a) and group B (b of n_b); +0.5 continuity."""
    if risk:
        pa, pb = (a + .5) / (n_a + 1), (b + .5) / (n_b + 1)
        log_r = math.log(pa / pb)
        se = math.sqrt(1 / (a + .5) - 1 / (n_a + 1) + 1 / (b + .5) - 1 / (n_b + 1))
    else:
        w, x, y, q = a + .5, n_a - a + .5, b + .5, n_b - b + .5
        log_r = math.log(w * q / (x * y))
        se = math.sqrt(1 / w + 1 / x + 1 / y + 1 / q)
    return math.exp(log_r), math.exp(log_r - z * se)


def benign_calibration(recs, benign_or, strict=True, z=1.96):
    """Benign test. A deviation key is benign unless failed runs show it more often than
    successful runs: point odds ratio >= benign_or, or (strict) its 95% lower bound."""
    CF = [r for r in recs if not r["success"]]
    CS = [r for r in recs if r["success"]]
    keys = sorted({v["key"] for r in recs for v in r["violations"]})
    has = lambda r, k: any(v["key"] == k for v in r["violations"])
    cnt = {k: (sum(has(r, k) for r in CF), sum(has(r, k) for r in CS)) for k in keys}
    est = {k: _ratio_low(f, len(CF), s_, len(CS), z, risk=False) for k, (f, s_) in cnt.items()}
    if strict:
        # a stall means "the run stopped here": it never occurs in successful runs, so the
        # failure-vs-success comparison says nothing about it; it is never benign
        benign = {k for k in keys if est[k][1] < benign_or and "|stall|" not in k}
    else:
        benign = {k for k in keys if cnt[k][0] > 0 and est[k][0] < benign_or}
    for r in recs:
        for v in r["violations"]:
            v["benign"] = v["key"] in benign
    shares = {k: {"fail": round(cnt[k][0] / max(len(CF), 1), 3), "success": round(cnt[k][1] / max(len(CS), 1), 3),
                  "fail_n": cnt[k][0], "success_n": cnt[k][1], "odds_ratio": round(est[k][0], 2),
                  "odds_ratio_low95": round(est[k][1], 2), "recoverable": k in benign} for k in keys}
    return shares


MIN_WITH, MIN_FAIL_WITH = 5, 3     # recovered test: minimum evidence for "carried over"


def recovery_calibration(recs, stages, benign_or, z=1.96):
    """Recovered test. For each deviation key in stage s: among runs that completed the stage
    after s, compare the failure rate of runs with and without the deviation. If the 95% lower
    bound of that risk ratio is >= benign_or the problem was carried over, so the deviation is not
    recovered even though a later stage completed."""
    R = recs
    keys = sorted({v["key"] for r in R for v in r["violations"]})
    has = lambda r, k: any(v["key"] == k for v in r["violations"])
    out = {}
    for k in keys:
        s = k.split("|")[0]
        i = stages.index(s) if s in stages else -1
        if i < 0 or i + 2 >= len(stages):
            continue          # completing the final stage means success: nothing to compare
        nxt = stages[i + 1]
        P = [r for r in R if nxt in r.get("done_stages", ())]
        w = [r for r in P if has(r, k)]
        wo = [r for r in P if not has(r, k)]
        if not w or not wo:
            continue
        a = sum(not r["success"] for r in w); b = sum(not r["success"] for r in wo)
        rr, low = _ratio_low(a, len(w), b, len(wo), z, risk=True)
        if len(w) < MIN_WITH or a < MIN_FAIL_WITH:
            low = 0.0              # too few runs with the deviation (or failing with it) to call it carried over
        out[k] = {"past_stage": nxt, "with": len(w), "fail_with": a, "without": len(wo), "fail_without": b,
                  "risk_ratio": round(rr, 2), "risk_ratio_low95": round(low, 2), "carried_over": low >= benign_or}
    for r in recs:
        for v in r["violations"]:
            carried = out.get(v["key"], {}).get("carried_over", False)
            v["carried_over"] = bool(v.get("later_completed") and carried)
            v["recovered"] = bool(v.get("later_completed") and not carried)
    return out


def select_origin(r, home, cfg):
    """One origin per failed rollout, reported at the stage where it was detected."""
    if r["success"]:
        r["origin"] = None
        return
    ok = [v for v in r["violations"] if not v["recovered"] and not v["benign"]]
    tiers = [[v for v in ok if v["kind"] in SEMANTIC]]
    if cfg.knn_tier:
        tiers.append([v for v in ok if v["kind"] in STATE_SUPPORT])
    tiers.append([v for v in ok if v["kind"] == "stall"])
    o = next((t[0] for t in tiers if t), None)
    r["surfaced_stage"] = r.get("manifest_stage")
    if o:
        r.update(origin_stage=o["stage"], attributed_stage=o["stage"], interval=o["interval"],
                 signal=f'{o["family"]}:{o["feature"]}', frame=o["frame"], abstain=False,
                 detail=o.get("detail"), persistent=True, recovered=False, uncertain=False)
        r["origin"] = {"stage": o["stage"], "check": o.get("check"), "check_name": o.get("check_name"),
                       "observation": o.get("detail"), "frame": o["frame"],
                       "carried_over": bool(o.get("carried_over")),
                       "surfaced_stage": r["surfaced_stage"], "uncertain": False}
    elif cfg.strict_origin and r.get("manifest_stage"):
        # every deviation is benign or recovered: report where the run stopped, marked uncertain
        s = r["manifest_stage"]
        r.update(origin_stage=s, attributed_stage=s, interval="stage", signal="fallback:stopped_stage",
                 frame=None, abstain=False, detail=None, persistent=False, recovered=False, uncertain=True)
        r["origin"] = {"stage": s, "check": "fallback", "check_name": "stage where the run stopped",
                       "observation": None, "frame": None, "carried_over": False,
                       "surfaced_stage": s, "uncertain": True}
    else:
        r.update(origin_stage=None, attributed_stage=None, abstain=True,
                 signal="only_recoverable_deviations" if any(not v["recovered"] for v in r["violations"]) else "none_found")
        r["origin"] = None
