#!/usr/bin/env python3
"""Write FAILURE_ANALYSIS.md for one failure-analysis run: measured facts about the policies and the privileged code's demos.
Task-agnostic: reads the run's node view (attr.json, risks.json, facts.json) and run.json (which evaluations and
privileged-code demos were analysed; its key `privileged code` names the demo data).

The failure analysis reports facts only; it never names a cause or a repair. Section names: Scores, Failure starts,
Failure endings, Precise moments (with Spread vs tolerance and Approach profile), Learnability risks (Code hesitations,
Code modes, Robot contacts, Large wrist turns).

  python -m <package>.write --run RUN [--out RUN/FAILURE_ANALYSIS.md]
"""
import argparse
import collections
import json
import os

MOMENT_NODES = 3          # at most this many nodes get precise moments: the top failure-start nodes ...
MOMENT_SHARE = 0.15       # ... that hold at least 15% of the failures (the top node is always shown)
PAIRS_PER_NODE = 3        # (moment, quantity) pairs detailed per node, the most separating first
RISK_RATIO, RISK_N = 2.0, 20   # contacts / wrist turns: shown if policy runs that do it fail >= 2x as often (n >= 20)
MAX_HESITATIONS = 6



def load(p):
    return json.load(open(p)) if p and os.path.exists(p) else None


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    return "\n".join(out + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def pct(n, d):
    return f"{100 * n / d:.0f}%" if d else "–"


def unit(q):
    return " mm" if "(mm)" in q else "°" if "(deg)" in q else "%" if "(%)" in q else ""


def fmt(x, q):
    if x is None:
        return "–"
    if x == float("inf"):
        return "beyond every bin"
    return f"{x:.0f}" if unit(q) else f"{x:.2f}"


def bin_name(b, q):
    if b["bin"] == "inside":
        return "inside the demo range"
    lo, hi = b["bin"]
    u = unit(q)
    return f"{fmt(lo, q)}–{fmt(hi, q)}{u} beyond it" if hi is not None else f"> {fmt(lo, q)}{u} beyond it"


def failures_by_node(attr):
    by = collections.defaultdict(list)
    for r in attr["records"]:
        if not r["success"]:
            by[(r.get("origin") or {}).get("stage")].append(r)
    return by


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True); ap.add_argument("--out")
    a = ap.parse_args()
    R = os.path.realpath(a.run)
    run = load(f"{R}/run.json")
    view = f"{R}/node_view"
    attr, facts = load(f"{view}/attr.json"), load(f"{view}/facts.json")
    risks = (load(f"{view}/risks.json") or {}).get("risks", [])
    order = facts["order"]
    groups = list(run["groups"])
    by_group = "by run group (" + "/".join(groups) + ")"

    L = []; w = L.append
    w(f"# Failure analysis: {run['name']}\n")
    w(f"Measured facts about the policies in {', '.join(f'`{g}`' for g in groups)} and the privileged-code demos in "
      f"`{run['data']}`. The file names no causes and no repairs.\n")

    # 1. Scores
    w("## 1. Scores\n")
    rows = []
    for g, v in run["groups"].items():
        rows.append([f"`{g}`", f"{v['num_success']}/{v['num_trials']}" if v.get("num_trials") else "–",
                     v["recorded"], v["recorded_failed"]])
    w("Each run group is one evaluation (`results/evals/<group>`).\n")
    w(table(["run group", "evaluation success", "recorded runs analysed", "of them failed"], rows) + "\n")

    recs = attr["records"]
    F = [r for r in recs if not r["success"]]
    by = failures_by_node(attr)
    runs = facts["runs"]

    # 2. Failure starts
    w("## 2. Failure starts\n")
    w(f"{len(recs)} recorded policy runs, {len(F)} failed. Each run is split into the "
      "privileged code's nodes by matching its states to the privileged code's demos; a failed run is counted once, at the node "
      "where it first departs from the demos in a way that is rarer in successful runs.\n")
    rows = []
    for nd in order:
        rs = by.get(nd, [])
        if not rs:
            continue
        seeds = "/".join(str(sum(1 for r in rs if r["group"] == s)) for s in groups)
        later = collections.Counter(r.get("surfaced_stage") or r.get("manifest_stage") for r in rs)
        later.pop(nd, None); later.pop(None, None)
        picks = [next((r for r in rs if r["group"] == s), None) for s in groups]
        ex = "<br>".join(f"`{r['group']}` `{r['episode']}`" + (f" frame {(r.get('origin') or {}).get('frame')}"
                         if (r.get("origin") or {}).get("frame") is not None else "") for r in picks if r)
        row = [f"**{nd}**", f"{len(rs)} ({pct(len(rs), len(F))})"]
        rows.append(row + [seeds, ", ".join(f"{k} {v}" for k, v in later.most_common(2)) or "–", ex or "–"])
    w(table(["node", "failures start here", by_group, "then stopped in", "example runs"], rows) + "\n")

    # 3. Failure endings
    w("## 3. Failure endings\n")
    w("The last state of each failed run.\n")
    ends = collections.Counter(); per = collections.defaultdict(collections.Counter)
    for v in runs.values():
        if not v["success"]:
            ends[v["ended"]] += 1; per[v["ended"]][v["seed"]] += 1
    rows = [[e_, n, "/".join(str(per[e_].get(s, 0)) for s in groups)]
            for e_, n in ends.most_common(5)]
    w(table(["last state", "failed runs", by_group], rows) + "\n")

    # 4. Precise moments
    ranked = sorted(order, key=lambda nd: -len(by.get(nd, [])))
    top = [nd for i, nd in enumerate(ranked[:MOMENT_NODES]) if by.get(nd) and (i == 0 or len(by[nd]) >= MOMENT_SHARE * len(F))]
    w("## 4. Precise moments\n")
    w("A *moment* is an event the privileged code performs in a node in most of its demos: an object grasped or released, or "
      "a held object first touching a surface. At each moment in the top failure-start nodes, the quantities that "
      "best tell failed from successful runs are measured; the most separating ones are detailed below. Values are "
      "binned by how far they lie beyond the **demo range** (5th–95th percentile of the privileged code's demos).\n")
    w("- **Spread vs tolerance**: *tolerance seen* = how far beyond the demo range the failure rate stays within "
      "10 points of its in-range value; *policy spread* = how far beyond the range 90% of the policy runs are.")
    w("- **Approach profile**: the same quantity 40, 20 and 10 steps before the moment and at it (medians).\n")
    for nd in top:
        ms = [m for m in facts["moments"] if m["node"] == nd]
        w(f"### {nd}  ({len(by[nd])} failures start here)\n")
        if not ms:
            w("The privileged code grasps, releases or touches nothing here in most demos: no moment to measure.\n")
            continue
        rows = []
        for m in ms:
            sep = "; ".join(q["quantity"] for q in m["quantities"]) or "none separates them clearly"
            rows.append([f"{m['event']} (privileged code: {100 * m['demo_share']:.0f}% of demos)",
                         f"{m['policy_runs_at_moment']} ({m['failed_at_moment']} failed, {pct(m['failed_at_moment'], m['policy_runs_at_moment'])})",
                         f"{m['not_reached']} ({m['not_reached_failed']} failed)", sep])
        w(table(["moment", "runs that reach it", "runs that never reach it", "quantities that separate failed from successful runs"], rows) + "\n")
        pairs = sorted(((m, q) for m in ms for q in m["quantities"]), key=lambda mq: -mq[1]["separation"])[:PAIRS_PER_NODE]
        for m, q in pairs:
            qn = q["quantity"]; u = unit(qn)
            w(f"**{m['event']} → {qn}**\n")
            w(f"- Demo range {fmt(q['demo_p5'], qn)}–{fmt(q['demo_p95'], qn)}{u} · successful runs: median "
              f"{fmt(q['success_median'], qn)}{u} · failed runs: median **{fmt(q['failed_median'], qn)}{u}**"
)
            tol = q.get("tolerance_seen")
            w(f"- Spread vs tolerance: tolerance seen **{fmt(tol, qn)}{u if tol not in (None, float('inf')) else ''}** "
              f"beyond the demo range · policy spread **{fmt(q['policy_spread_p90'], qn)}{u}** beyond it"
 + "\n")
            w(table(["value at this moment", "runs", "failure rate", "below / above the range"],
                    [[bin_name(b, qn), b["runs"], f"{pct(b['failed'], b['runs'])} ({b['failed']} failed)",
                      "–" if b["bin"] == "inside" else f"{b['below']} / {b['above']}"] for b in q["bins"]]) + "\n")
            w(table(["approach profile", *[("at the moment" if p["steps_before"] == 0 else f"{p['steps_before']} steps before")
                                          for p in q["profile"]]],
                    [[grp, *[f"{fmt(p[key], qn)}{u}" for p in q["profile"]]]
                     for grp, key in (("demos", "demo"), ("successful runs", "successful"), ("failed runs", "failed"))]) + "\n")

    # 5. Learnability risks
    w("## 5. Learnability risks\n")
    w("Learnability risks: things in the privileged code's own demos that policies may find hard to learn, each with what "
      "happened to the policy runs analysed here.\n")
    w("### Code hesitations\n")
    w("Parts of a node (in ≥ 20% of its demos) where the hand moves at under 25% of the privileged code's normal speed for "
      "≥ 5 steps while the gripper and wrist are not acting.\n")
    hes = sorted([r for r in risks if r["kind"] == "hesitation"], key=lambda r: -r["failures_here"])[:MAX_HESITATIONS]
    if hes:
        rows = []
        for r in hes:
            long = r["wait_p90"] > 1.5 * r["wait"]
            how = f"~{r['wait']:.0f} steps (≥ {r['wait_p90']:.0f} in 10% of demos)" if long else f"~{r['wait']:.0f} steps"
            rows.append([r["node"], r["part"], f"{100 * r['demo_share']:.0f}%", how,
                         "yes" if r.get("nothing_else_changes") else "no",
                         f"{r['failures_here']} of {r['failures']}"])
        w(table(["node", "part", "demos", "hand nearly still for", "nothing else changes", "failures that start here"], rows) + "\n")
    else:
        w("None found.\n")

    w("### Code modes\n")
    w("Nodes where the privileged code's demos split into two clear groups (≥ 10% each) by how the node ends: the hand's "
      "heading relative to an object, the node's length, or the still steps before it ends. Policy runs are assigned to "
      "the group nearest to how they end the node.\n")
    if facts["modes"]:
        rows = []
        for m in facts["modes"]:
            for gi, gr in enumerate(m["groups"]):
                u = unit(m["feature"])
                lo_, hi_ = gr["value_p10"], gr["value_p90"]
                rng = f"≈ {(lo_ + hi_) / 2:.0f}{u}" if hi_ - lo_ < 2 else f"{lo_:.0f}–{hi_:.0f}{u}"
                st = "no runs end this node" if gr["policy_runs"] == 0 else \
                     f"{gr['policy_runs']} runs, {pct(gr['policy_runs_failed'], gr['policy_runs'])} fail"
                rows.append([m["node"] if gi == 0 else "", m["feature"] if gi == 0 else "", f"{gr['group']}: {rng}",
                             f"{100 * gr['demo_share']:.0f}%", f"{gr['length_median']:.0f}", f"{gr['still_end_median']:.0f}", st])
        w(table(["node", "split by", "group", "demos", "node length (steps)", "still steps before it ends",
                 "policy runs ending the node this way"], rows) + "\n")
    else:
        w("None found.\n")

    def shown(r):
        if r["policy_runs_with"] < RISK_N or not r["policy_runs_without"]:
            return False
        return r["fail_with"] >= RISK_RATIO * max(r["fail_without"], 1e-9)

    for kind, title, rule in (
            ("robot_contact", "Robot contacts",
             "A robot part other than the fingers touches something in ≥ 2% of a node's demos."),
            ("large_wrist_turn", "Large wrist turns",
             "2–30% of a node's demos turn the wrist far more than usual (more than max(median + 30°, 2 × median)).")):
        w(f"### {title}\n")
        w(rule + f" Shown when policy runs that do it fail ≥ {RISK_RATIO:.0f}× as often as the rest (≥ {RISK_N} runs).\n")
        rs = [r for r in risks if r["kind"] == kind and shown(r)]
        if not rs:
            w("None shown.\n")
            continue
        rows = []
        for r in rs:
            what = f"{r['part']} touches {r['object']}" if kind == "robot_contact" else \
                   f"turn > {r['threshold_deg']}° (usual {r['typical_deg']}°)"
            rows.append([r["node"], what, f"{100 * r['demo_share']:.0f}%",
                         f"{r['policy_runs_with']}",
                         f"{100 * r['fail_with']:.0f}% vs {100 * r['fail_without']:.0f}%"])
        w(table(["node", "what", "demos", "policy runs that do it", "failure rate: they vs the rest"], rows) + "\n")

    # 6. Files
    ws = run.get("workspace") or R
    rel = lambda p: os.path.relpath(p, ws)
    w("## 6. Files and data\n")
    w(f"Paths relative to `{ws}`.\n")
    w(f"- `{rel(view)}/runs.csv`: one row per recorded run: run group, episode, success, failure-start node, last "
      "state, and every precise-moment quantity above.")
    w(f"- `{rel(view)}/attr.json`, `risks.json`, `facts.json`, `steps.json`: everything behind sections 2–5.")
    w(f"- `{rel(R)}/demo_tracks/`, `{rel(R)}/rollouts/<run group>/`: the per-step tracks of every analysed privileged code "
      "demo and policy run (policy groups also link their recorded `states`).")
    w(f"- Privileged-code demos: `{rel(run['demos'])}`; recorded runs: " + ", ".join(f"`{rel(v['dir'])}`" for v in run["groups"].values()) + ".")
    w("")
    unit_of_opening = load(f"{view}/node_view.json")["describe"].get("opening_unit", "mm")
    w("Data conventions (tracks):\n")
    w("- World frame, metres, z up. Positions `tracks/pos/<entity>` (x, y, z); rotations `tracks/rot/<entity>` "
      "(3×3, columns = the entity's x, y, z axes in the world frame). `gripper` is the hand that handles the objects.")
    w("- `tracks/booleans/<object>.held` (both fingers touch it), `<object>.supported.<surface>`; "
      f"`tracks/scalars/gripper.opening` ({unit_of_opening}); `tracks/joints` (that arm's joints, rad); articulated parts in "
      "`tracks/scalars/<name>.joint`.")
    for line in run.get("conventions", []):
        w(f"- {line}")
    w("")
    out = a.out or f"{R}/FAILURE_ANALYSIS.md"
    open(out, "w").write("\n".join(L) + "\n")
    print(out)


if __name__ == "__main__":
    main()
