"""Failure attribution: where each failed policy run first departs from the privileged code.

  1. stage reference      (progress.StageModel, reference.StateSupportModel: from demos only)
  2. deviation detection  (timing, path and state over each stage; contact moments within it; robot contacts)
  3. origin selection     (origin: benign and recovered tests, semantic first, earliest)
  4. behaviour grounding  (grounding: nearest labelled privileged code states from the same stage)
  5. aggregation          (aggregate.failure_map)

The stages are whatever the task file lists; in the failure analysis they are the privileged code's nodes
(node_view.py writes that task file).

  python -m <package>.attribute --run RUN --task node_view/task.json --demo-tracks node_view/demo_tracks \
      --demo-nodes node_view/demos/demo.hdf5 --policy LABEL=node_view/rollouts/LABEL [...] --robot-contact --out attr.json
"""
from __future__ import annotations

import argparse
import json
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

from . import aggregate, deviations, grounding, origin, robot_contact
from .config import DEFAULT, Config
from .episodes import iter_policy_runs, load_behaviour_labels, load_demos_of_code
from .interaction import contact_pose_envelopes, placement_envelopes
from .progress import StageModel
from .reference import StateSupportModel, behaviour_homes, joint_ranges, recovered_in_support

def run(a, cfg: Config):
    task = json.load(open(a.task)); stages = [s["id"] for s in task["stages"]]
    fit, calib, test = load_demos_of_code(a.demo_tracks, stages)
    labels = load_behaviour_labels(a.demo_nodes)
    home = behaviour_homes(fit, labels, stages)
    models = {s: StateSupportModel(s, fit, calib, test, task, labels, cfg.alpha) for s in stages}
    prog = StageModel(a.task, task, stages, fit, calib, test, cfg)
    plabs = {s: grounding.stage_labels(models[s], fit, task, s) for s in stages}
    jr = joint_ranges(fit, stages)
    scene = import_module(f"{__package__}.scene").Scene(a.run)
    readers, env = contact_pose_envelopes(task, scene, a.demo_nodes, stages, fit, calib, test, labels, cfg.alpha)
    place = placement_envelopes(task, scene, a.demo_nodes, stages, fit + calib, cfg)
    ctx = SimpleNamespace(cfg=cfg, task=task, stages=stages, models=models, prog=prog, phase_labels=plabs,
                          joint_ranges=jr, contact_readers=readers, contact_env=env, placement=place,
                          knn_recovered=lambda e, s: recovered_in_support(e, models, task, stages, s))
    rc = None
    if a.robot_contact:
        rc_reader = robot_contact.ContactReader(a.task, scene)
        rc_norms, rc_n = robot_contact.demo_norms(rc_reader, a.demo_nodes, fit, stages)
        rc = (robot_contact, rc_reader, rc_norms)
    recs = []
    for spec in a.policy:
        for lab, e, states in iter_policy_runs(spec, stages):
            vs = deviations.detect(e, states, ctx)
            if rc:
                vs += rc[0].detect(e, states, rc[1], rc[2], stages)
            vs = origin.annotate(e, vs, ctx)
            recs.append({"episode": f"ep_{e.seed}", "group": lab, "success": e.success,
                         "manifest_stage": e.stalled_stage(),
                         "done_stages": [st for st in stages if st in e.done_at], "violations": vs})
    prog_out = {s: {"entity": prog.ent[s], "r_approach": prog.r_approach[s],
                    "tau": {"complete": prog.tau[s].get("stage"), "stage": prog.tau[s].get("stage")},
                    "demo": {"dt_p50": {"complete": prog.demo_stats[s]["dt_p50"].get("stage"), "stage": prog.demo_stats[s]["dt_p50"].get("stage")},
                                "dt_cv": {"complete": prog.demo_stats[s]["dt_cv"].get("stage"), "stage": prog.demo_stats[s]["dt_cv"].get("stage")},
                                "interval": {"complete": prog.demo_stats[s]["interval"].get("stage"), "stage": prog.demo_stats[s]["interval"].get("stage")}},
                    "stage_check": {"tau_duration": prog.tau[s].get("stage"),
                                    "duration_p50": prog.demo_stats[s]["dt_p50"].get("stage"),
                                    "duration_cv": prog.demo_stats[s]["dt_cv"].get("stage"),
                                    "path": prog.demo_stats[s]["interval"].get("stage")},
                    "test_false_alarm": prog.fa[s]} for s in stages}
    shares = origin.benign_calibration(recs, cfg.benign_or, strict=cfg.strict_origin, z=cfg.ci_z)
    recovery = (origin.recovery_calibration(recs, stages, cfg.benign_or, z=cfg.ci_z)
                if cfg.strict_origin else {})
    for r in recs:
        origin.select_origin(r, home, cfg)
    out = {"stage_units": stages,
           "check_names": {"timing": "stage duration", "path": "stage path", "state": "privileged-code-supported state",
                           "contact": "physical contact observation", "stall": "stage did not complete"},
           "config": {k: list(v) if isinstance(v, tuple) else v for k, v in vars(cfg).items()},
           "placement": {s: {k: v for k, v in P.items() if k != "reader"} for s, P in place.items()},
           "alpha": cfg.alpha,
           "progress": prog_out,
           "thresholds": {s: {"tau_state": m.tau, "tau_milestone": m.tau_m, "test_false_alarm": m.test_fa,
                              "max_demo_duration": m.max_dur} for s, m in models.items()},
           "contact_envelope": env, "node_home": {},
           "robot_contact_norms": ({s: {f"{p[0]}~{p[1]}": v for p, v in d.items()} for s, d in rc[2].items()} if rc else None), "violation_shares": shares, "recovery": recovery,
           "groups": sorted({r["group"] for r in recs}), "failures": aggregate.failure_map(recs), "records": recs}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True, help="the failure analysis run directory (the Scene reads its sources.json)")
    ap.add_argument("--task", type=Path, required=True); ap.add_argument("--demo-tracks", type=Path, required=True)
    ap.add_argument("--demo-nodes", type=Path, required=True, help="demo.hdf5 (states and node labels)")
    ap.add_argument("--policy", action="append", required=True, help="LABEL=DIR of recorded runs with tracks")
    ap.add_argument("--robot-contact", action="store_true",
                    help="also check robot contacts the privileged code rarely makes (recomputed from recorded states)")
    ap.add_argument("--config", help="JSON overrides of config.Config fields")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    over = json.loads(a.config) if a.config else {}
    if "phases" in over:
        over["phases"] = tuple(over["phases"])
    cfg = Config(**{**vars(DEFAULT), **over})
    out = run(a, cfg)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps({k: out[k] for k in ("groups", "failures")}, indent=1, default=float))


if __name__ == "__main__":
    main()
