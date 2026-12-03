"""Aggregation: the failure map over policy runs (which stage, what evidence)."""
from __future__ import annotations

from collections import Counter


def failure_map(recs):
    F = [r for r in recs if not r["success"]]
    return {"runs": len(recs), "failures": len(F),
            "origin_by_stage": dict(Counter(r["attributed_stage"] for r in F if r.get("attributed_stage")).most_common()),
            "origin_by_signal": dict(Counter(r["signal"].split(":")[0] for r in F if r.get("attributed_stage")).most_common()),
            "origin_by_stage_signal": [[list(k), v] for k, v in Counter(
                (r["attributed_stage"], r["signal"]) for r in F if r.get("attributed_stage")).most_common(8)],
            "origin_to_surfaced": [[list(k), v] for k, v in Counter(
                (r["attributed_stage"], r.get("surfaced_stage")) for r in F if r.get("attributed_stage")).most_common()],
            "uncertain_origins": sum(1 for r in F if r.get("uncertain")),
            "no_origin": dict(Counter(r["signal"] for r in F if not r.get("attributed_stage")))}
