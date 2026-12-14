"""Evaluate a graph (`--graph workflow/`) or a code policy (`--policy policy.py`) on a task's split.

    python -m sim_adapters.rollout --task WS/task.json --graph WS/workflow --split development \
        --workers 8 --output WS/development.json

Development episodes are charged to the task's budget ledger before the simulator
starts. `--check` runs the static checks only (graph lint and preflight, or loading the
policy) and spends nothing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim_adapters import profiles, site  # noqa: E402
from sim_adapters.backends.base import load_backend  # noqa: E402
from sim_adapters.episodes import load_partial_trials, record_partial  # noqa: E402
from sim_adapters.evidence import PINNED_MARGIN  # noqa: E402
from sim_adapters.graph_report import graph_analysis, graph_lint, summary_trial, tally  # noqa: E402
from sim_adapters.spec import acceptance_report, apply_time_limit, load_task_spec, speed_report  # noqa: E402
from sim_adapters.stop_after import stopped, stopping_copy  # noqa: E402

def atomic_write_json(path: Path, value: Any) -> None:
    """Write a complete JSON document or leave the previous one intact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    os.replace(temporary, path)


def artifact_sha256(path: Path) -> str:
    """Stable hash of a code file or a workflow directory."""
    if path.is_file():
        return hashlib.sha256(path.read_bytes()).hexdigest()
    digest = hashlib.sha256()
    for file in sorted(p for p in path.rglob("*") if p.is_file() and "__pycache__" not in p.parts):
        digest.update(str(file.relative_to(path)).encode())
        digest.update(b"\0")
        digest.update(file.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _reason_head(trial: Mapping[str, Any]) -> str:
    """Bucket on the stable part of a termination reason (the full string stays on the trial).

    A graph's node error buckets by its node, since every one of them starts `PipelineError:`.
    """
    reason = str(trial.get("termination_reason") or "")
    if "first node error -- " in reason:
        return "node_error: " + reason.split("first node error -- ", 1)[1].split(":", 1)[0]
    return reason.split(" ", 1)[0] or "unknown"


def failure_summary(trials: list[dict[str, Any]]) -> dict[str, Any]:
    """Bucket the failures so triage starts from a pattern instead of a JSON dump.

    `failed_seeds` is the screening set for the next iteration: feed it back with
    `--seeds-from <this report> --only-failures`.
    """
    failures = [trial for trial in trials if not trial["success"]]
    successes = [trial for trial in trials if trial["success"]]
    steps = sorted(trial["steps"] for trial in trials) or [0]
    percentile = lambda q: steps[min(len(steps) - 1, int(q * (len(steps) - 1)))]  # noqa: E731
    return {
        "num_failure": len(failures),
        "failed_seeds": [trial["seed"] for trial in failures],
        "pinned_joints": {
            "margin_below": PINNED_MARGIN,
            "in_failures": tally(name for trial in failures for name in trial.get("pinned_joints") or []),
            "in_successes": tally(name for trial in successes for name in trial.get("pinned_joints") or []),
        },
        "by_termination_reason": tally(_reason_head(trial) for trial in failures),
        "by_close_kind": tally(trial.get("close_kind") for trial in failures),
        "steps_p50_p90_p99": [percentile(0.50), percentile(0.90), percentile(0.99)],
        **_object_counts(trials),
    }


def _object_counts(trials: list[dict[str, Any]]) -> dict[str, Any]:
    """Per-object scoring, for backends whose success detail counts objects (`objects_sorted` /
    `objects_total`, e.g. the organizer): how many objects ended where they belong, over all trials."""
    rows = [((trial.get("final") or {}).get("metrics") or {}).get("success_detail") or {} for trial in trials]
    rows = [r for r in rows if "objects_total" in r]
    if not rows:
        return {}
    done = sum(int(r["objects_sorted"]) for r in rows)
    total = sum(int(r["objects_total"]) for r in rows)
    missed = tally(str(int(r["objects_total"]) - int(r["objects_sorted"])) for r in rows)
    kinds: dict[str, list[int]] = {}
    for r in rows:
        for name, ok in (r.get("sorted") or {}).items():
            k = kinds.setdefault(name.rstrip("0123456789").rstrip("_"), [0, 0])
            k[0] += int(bool(ok))
            k[1] += 1
    return {"objects": {
        "sorted": done, "total": total, "rate": round(done / max(1, total), 4),
        "mean_fraction_per_trial": round(sum(float(r.get("sorted_fraction", 0)) for r in rows) / len(rows), 4),
        "trials_by_objects_missed": dict(sorted(missed.items(), key=lambda kv: int(kv[0]))),
        "by_kind": {k: {"sorted": v[0], "total": v[1], "rate": round(v[0] / max(1, v[1]), 4)} for k, v in kinds.items()},
        **_loose_counts(rows),
    }}


def _loose_counts(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """When the detail also splits objects by where they started (`loose_sorted` / `loose_total`: the ones that
    had to be moved), the same rate over those alone (objects that started in place excluded)."""
    rows = [r for r in rows if "loose_total" in r]
    if not rows:
        return {}
    done = sum(int(r["loose_sorted"]) for r in rows)
    total = sum(int(r["loose_total"]) for r in rows)
    return {"moved_objects": {"sorted": done, "total": total, "rate": round(done / max(1, total), 4),
                              "note": "objects that started on the mat (had to be moved); started-in-place ones excluded"}}


def _acceptance_counts(trials: list[dict[str, Any]], successes: int, task: Mapping[str, Any]) -> tuple[int, int]:
    """What the acceptance threshold is applied to: episodes (default), or objects when the task sets
    `evaluation.acceptance_metric = "objects"` (objects that ended where they belong, over all trials)."""
    if task["evaluation"].get("acceptance_metric") == "objects":
        counted = _object_counts(trials).get("objects")
        if counted:
            return counted["sorted"], counted["total"]
    return successes, len(trials)


def split_pool(task: Mapping[str, Any], split: str, spare: bool = False) -> range:
    """The split's seeds; `spare`: and as many after them, which replace the start scenes the benchmark leaves out."""
    declared = task["evaluation"]["splits"][split]
    return range(declared["seed_start"], declared["seed_start"] + declared["num_trials"] * (2 if spare else 1))


def budget_ledger(task: Mapping[str, Any], override: Path | None = None) -> Path:
    """The one ledger for this workspace; `--output` cannot move it."""
    if override is not None:
        return override
    configured = (task.get("evaluation") or {}).get("budget_ledger")
    return Path(configured) if configured else site.runs_root() / task["id"] / "budget.json"


def spend_budget(task: Mapping[str, Any], ledger: Path, split: str, episodes: int) -> dict[str, Any]:
    """Charge this run against the development budget, refusing it if nothing is left."""
    cap = int(task["evaluation"].get("development_episode_budget", 0))
    state = json.loads(ledger.read_text()) if ledger.exists() else {
        "task": task["id"], "development_episode_budget": cap, "spent": 0, "runs": []}
    if split != "development" or cap <= 0:
        return state
    remaining = cap - int(state["spent"])
    if episodes > remaining:
        raise SystemExit(f"development budget exhausted: {episodes} episodes requested, {remaining} of "
                         f"{cap} left (ledger {ledger}). Shrink the run or stop developing and go final.")
    state["spent"] = int(state["spent"]) + episodes
    state["remaining"] = cap - state["spent"]
    return state


def select_seeds(args: argparse.Namespace, seed_start: int, num_trials: int) -> list[int]:
    """An explicit list, a prior report, or the split range."""
    if args.seeds:
        return [int(value) for value in args.seeds.split(",")]
    if not args.seeds_from:
        return list(range(seed_start, seed_start + num_trials))
    trials = json.loads(args.seeds_from.read_text()).get("trials") or []
    if not trials:
        raise SystemExit(f"{args.seeds_from} has no trials to take seeds from")
    if not args.only_failures:
        return [int(trial["seed"]) for trial in trials]
    failed = [int(trial["seed"]) for trial in trials if not trial["success"]]
    passed = [int(trial["seed"]) for trial in trials if trial["success"]]
    guard: list[int] = []
    if args.regression_guard > 0 and passed:
        stride = max(1, len(passed) // args.regression_guard)  # evenly spaced, reproducible
        guard = passed[::stride][:args.regression_guard]
    if not failed and not guard:
        raise SystemExit(f"{args.seeds_from} has no failures to screen against")
    return sorted(set(failed + guard))


def static_checks(backend: Any, mode: str, artifact: Path) -> tuple[dict | None, dict | None]:
    """Graph lint and preflight, or loading the policy. Raises on a blocking problem."""
    if mode == "code":
        backend.check_code_policy(artifact)
        return None, None
    if not (artifact / "workflow.json").is_file() and artifact.name != "workflow.json":
        raise SystemExit(f"graph must be a workflow directory or workflow.json: {artifact}")
    lint = graph_lint(artifact)
    preflight = backend.graph_preflight(artifact)
    for warning in lint.get("warnings", []):
        print(f"graph lint warning: {warning}", file=sys.stderr)
    for warning in preflight.get("warnings", []):
        print(f"graph validation warning: {warning['location']}: {warning['message']}", file=sys.stderr)
    if preflight.get("errors"):
        rendered = "\n".join(f"{row['location']}: {row['message']}" for row in preflight["errors"])
        raise SystemExit("graph contract preflight failed before spending an episode:\n" + rendered)
    return lint, preflight


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", required=True, type=Path)
    artifact = parser.add_mutually_exclusive_group(required=True)
    artifact.add_argument("--policy", type=Path)
    artifact.add_argument("--graph", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check", action="store_true", help="static checks only; spends no episode")
    parser.add_argument("--split", choices=("development", "final"), default="development")
    parser.add_argument("--num-trials", type=int)
    parser.add_argument("--seeds", help="comma-separated explicit seeds from the split's pool")
    parser.add_argument("--seeds-from", type=Path, help="reuse the seeds of a prior report")
    parser.add_argument("--only-failures", action="store_true",
                        help="with --seeds-from, run just the seeds that failed there")
    parser.add_argument("--regression-guard", type=int, default=30,
                        help="with --only-failures, also rerun this many seeds that passed")
    parser.add_argument("--horizon", type=int)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--video-dir", type=Path)
    parser.add_argument("--video-stride", type=int, default=4)
    parser.add_argument("--camera", default="agentview")
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--render-gpu-device-id", type=int,
                        help="render on this GPU; default spreads workers over site.toml's gpus")
    parser.add_argument("--failure-trace", type=int, default=40,
                        help="steps kept from the end of each failed episode; 0 disables")
    parser.add_argument("--failure-trace-episodes", type=int, default=20,
                        help="how many failed episodes keep their trace in the report")
    parser.add_argument("--trace-level", choices=("full", "summary", "none"), default="summary",
                        help="graph only: what each seed's GaP trace keeps. full: everything; summary: "
                             "every JSON file, camera images only for failed seeds; none: deleted once "
                             "the report has its evidence")
    parser.add_argument("--summary-only", action="store_true",
                        help="compact per-seed rows (no traces or node payloads) in the report")
    parser.add_argument("--stop-after-node",
                        help="graph only: run a copy of the workflow that ends right after this node "
                             "(<subgraph>.<node>, or a top-level node)")
    parser.add_argument("--resume", action="store_true",
                        help="resume an interrupted final split from crash-safe episode records")
    parser.add_argument("--graph-profile", "--profile", dest="profile", choices=profiles.PROFILES,
                        help="run under this profile instead of the task file's (its skill registries come from "
                             "the settings)")
    parser.add_argument("--graph-authored-profile", choices=profiles.PROFILES,
                        help="graph only: the profile the graph was written under, when neither its workflow.json "
                             "meta nor its workspace task.json records it (under hybrid a privileged graph's skill "
                             "names run as their `-privileged` bundles)")
    parser.add_argument("--ledger", type=Path, help="override the budget ledger; for tests, not for runs")
    parser.add_argument("--perception-perturbation", default="none",
                        help="vision or hybrid: perception errors, a preset name or a spec (sim_adapters/perturb)")
    args = parser.parse_args()
    if not args.check and args.output is None:
        parser.error("--output is required unless --check")
    if args.num_trials is not None and args.num_trials < 1 or args.workers < 1 or args.video_stride < 1:
        parser.error("num-trials, workers and video-stride must be positive")
    if args.video_dir and args.workers != 1:
        parser.error("video capture requires --workers 1")
    cap = int(os.environ.get("GAP_MAX_WORKERS") or 0)   # machine share of this run (set by whoever hosts it)
    if cap and args.workers > cap:
        print(f"note: --workers {args.workers} exceeds this machine's limit for this run; using {cap}", file=sys.stderr)
        args.workers = cap
    if args.seeds and args.seeds_from:
        parser.error("use either --seeds or --seeds-from, not both")
    if args.only_failures and not args.seeds_from:
        parser.error("--only-failures requires --seeds-from")
    if args.resume and args.split != "final":
        parser.error("--resume is limited to the unmetered final split")
    if args.policy is not None and (args.stop_after_node or args.trace_level != "summary"):
        parser.error("--stop-after-node and --trace-level are graph-only options")
    return args


def main() -> None:
    args = parse_args()
    task = load_task_spec(args.task)
    if args.profile and args.profile != profiles.profile_name(task):
        profiles.configure_task_profile(task, args.profile)
    backend = load_backend(task)
    mode = "graph" if args.graph is not None else "code"
    artifact = (args.graph or args.policy).resolve()
    # Under hybrid, a graph written under the privileged profile runs as a copy whose skill names follow the hybrid
    # registries (`<name>-privileged`); the graph itself is not modified.
    try:
        aliases = (profiles.skill_aliases(task, artifact, args.graph_authored_profile) if mode == "graph" else {})
    except (OSError, ValueError):
        aliases = {}                       # no readable workflow.json: static_checks says so
    checked = artifact
    if aliases:
        base = (args.output.parent / f"{args.output.stem}_traces" if args.output is not None
                else Path(tempfile.mkdtemp(prefix="hybrid_aliases_")))
        checked = profiles.aliased_copy(artifact, aliases, base.resolve() / "_skill_aliases" / "workflow")
    lint, preflight = static_checks(backend, mode, checked)
    if args.check:
        print(json.dumps({"lint": lint, "preflight": preflight, "artifact": str(artifact),
                          "ok": True}, indent=2))
        return

    split = task["evaluation"]["splits"][args.split]
    num_trials = args.num_trials if args.num_trials is not None else split["num_trials"]
    horizon = args.horizon if args.horizon is not None else split["horizon"]
    seeds = select_seeds(args, split["seed_start"], num_trials)
    pool = split_pool(task, args.split, backend.replaces_scenes and bool(args.seeds or args.seeds_from))
    stray = sorted({seed for seed in seeds if seed not in pool})
    if stray:
        raise SystemExit(f"seeds {stray[:5]}{' ...' if len(stray) > 5 else ''} are outside the "
                         f"{args.split} pool {pool.start}-{pool.stop - 1}")

    artifact_hash = artifact_sha256(artifact)
    profile = profiles.profile_name(task)
    run_identity = {"task": task["id"], "split": args.split, "artifact_sha256": artifact_hash,
                    "horizon": horizon, "seeds": seeds, "graph_profile": profile if mode == "graph" else None}
    perception = backend.parse_perception(args.perception_perturbation)
    hidden = False
    if not perception and task["environment"].get("perception_perturbation"):
        # A task-level setting is part of the environment: its draws stay out of every report.
        perception = backend.parse_perception(task["environment"]["perception_perturbation"])
        hidden = True
    if perception:
        if profile not in ("vision", "hybrid"):
            raise SystemExit("perception errors need a camera profile (vision or hybrid)")
        run_identity["perception_perturbation"] = perception  # never resume a clean run with it
    if args.stop_after_node:
        run_identity["stop_after_node"] = args.stop_after_node
    run_key = hashlib.sha256(json.dumps(run_identity, sort_keys=True).encode()).hexdigest()
    partial_dir = args.output.parent / f"{args.output.stem}_partial"
    recovered = load_partial_trials(partial_dir, run_key) if args.resume else {}
    pending = [seed for seed in seeds if seed not in recovered]

    ledger = budget_ledger(task, args.ledger)
    ledger_state = spend_budget(task, ledger, args.split, len(pending))
    config = {
        "task": str(args.task.resolve()), "profile": profile,
        "skill_registries": [str(path) for path in profiles.skill_paths(task)],
        "horizon": horizon, "workers": args.workers,
        "video_dir": str(args.video_dir.resolve()) if args.video_dir else None,
        "video_stride": args.video_stride, "camera": args.camera, "width": args.width,
        "height": args.height, "render_gpu": args.render_gpu_device_id,
        "trace_steps": max(0, args.failure_trace),
        "trace_level": args.trace_level if mode == "graph" else "none",
        "trace_dir": str((args.output.parent / f"{args.output.stem}_traces").resolve()),
        "partial_dir": str(partial_dir.resolve()), "run_key": run_key,
        "perception_perturbation": perception, "perception_hidden": hidden,
    }
    started = time.time()
    partial = partial_dir / f"worker_{os.getpid()}.jsonl"
    runnable = checked
    if args.stop_after_node:
        runnable = stopping_copy(checked, args.stop_after_node,
                                 Path(config["trace_dir"]) / "_stop_after" / "workflow")

    def run(wanted: list[int]) -> list[dict[str, Any]]:
        return backend.run_episodes(mode, runnable, wanted, config,
                                    lambda trial: record_partial(partial, run_key, trial)) if wanted else []

    new_trials = run(pending)
    trials = [recovered[seed] for seed in seeds if seed in recovered] + new_trials
    if backend.replaces_scenes and not (args.seeds or args.seeds_from):   # the next scenes replace the ones left out
        while missing := len(seeds) - sum(not trial.get("excluded") for trial in trials):
            spare = range(seeds[0] + len(trials), seeds[0] + len(trials) + missing)
            more = run([seed for seed in spare if seed not in recovered])
            new_trials += more
            trials += [recovered[seed] for seed in spare if seed in recovered] + more
    excluded = sorted(trial["seed"] for trial in trials if trial.get("excluded"))
    trials = sorted((trial for trial in trials if not trial.get("excluded")), key=lambda trial: trial["seed"])
    if excluded:
        seeds = [trial["seed"] for trial in trials]

    for trial in trials:
        if args.stop_after_node and stopped(trial):
            trial["termination_reason"] = f"stopped_after_node: {args.stop_after_node}"
            trial["close_kind"] = "stopped"
    apply_time_limit(trials, task)
    # Step traces and failure contexts stay on the lowest-numbered failures only, so the
    # same run always keeps the same episodes and a large sweep still writes a report that opens.
    failed_seeds = sorted(trial["seed"] for trial in trials if not trial["success"])
    kept = set(failed_seeds[:max(0, args.failure_trace_episodes)])
    for trial in trials:
        if trial["seed"] not in kept:
            trial["trace"] = None
            trial.pop("graph_failure_context", None)

    successes = sum(trial["success"] for trial in trials)
    rate = successes / len(trials) if trials else 0.0
    # A screened or hand-picked seed set is not the split population.
    represents_split = not (args.seeds or args.seeds_from)
    selection: dict[str, Any] = {
        "mode": "split" if represents_split else ("explicit" if args.seeds else "from_report"),
        "represents_split": represents_split}
    if args.seeds_from:
        selection.update(source=str(args.seeds_from.resolve()), only_failures=bool(args.only_failures),
                         regression_guard=args.regression_guard if args.only_failures else 0)
    report: dict[str, Any] = {
        "schema_version": "agent2policy-evaluation/2", "task": task["id"],
        "environment": task["environment"]["env_name"], "split": args.split,
        "graph_profile": profile, "artifact_type": mode, "artifact": str(artifact),
        "artifact_sha256": artifact_hash, "population": {"seeds": seeds}, "seed_selection": selection,
        "partial_recovery": {"directory": str(partial_dir.resolve()), "resumed": bool(args.resume),
                             "episodes_recovered": len(recovered), "episodes_executed": len(new_trials)},
        "budget": {"development_episode_budget": ledger_state["development_episode_budget"],
                   "spent_after_this_run": ledger_state["spent"],
                   "remaining": ledger_state["development_episode_budget"] - ledger_state["spent"],
                   "ledger": str(ledger.resolve())},
        "horizon": horizon, "num_trials": len(trials), "num_success": successes,
        "num_failure": len(trials) - successes, "success_rate": rate,
        "acceptance": acceptance_report(*_acceptance_counts(trials, successes, task), task, args.split) if represents_split else {
            "skipped": True,
            "reason": "this run used a selected seed set, which is not the split population; "
                      "rerun the full split before claiming an acceptance rate"},
        "failure_summary": failure_summary(trials),
        "speed": speed_report(trials, task),
        "elapsed_seconds": time.time() - started, "trials": trials,
    }
    if backend.replaces_scenes:
        report["excluded_seeds"] = excluded
    if mode == "code":
        report.update(policy=str(artifact), policy_sha256=artifact_hash)
    else:
        report.update(graph=str(artifact), graph_sha256=artifact_hash, skill_aliases=aliases,
                      graph_analysis=graph_analysis(trials),
                      graph_lint=lint, graph_contract_preflight=preflight,
                      graph_trace_policy={"level": args.trace_level, "stop_after_node": args.stop_after_node})
    report["report_level"] = "summary" if args.summary_only else "full"
    if args.summary_only:
        report["trials"] = [summary_trial(trial) for trial in trials]
    atomic_write_json(args.output, report)
    # One ledger line per execution, never overwritten.
    ledger_state["runs"].append({
        "finished": time.strftime("%Y-%m-%dT%H:%M:%S"), "split": args.split, "artifact_type": mode,
        "artifact_sha256": artifact_hash, f"{mode}_sha256": artifact_hash,
        "output": str(args.output.resolve()), "episodes": len(trials), "num_success": successes,
        "success_rate": rate, "represents_split": represents_split,
        "elapsed_seconds": report["elapsed_seconds"]})
    atomic_write_json(ledger, ledger_state)
    digest = {key: report[key] for key in ("num_trials", "num_success", "num_failure", "success_rate",
                                           "acceptance", "speed") if report[key] is not None}
    digest["failure_summary"] = {k: v for k, v in report["failure_summary"].items() if k != "failed_seeds"}
    if backend.replaces_scenes:
        digest["start_scenes_left_out"] = len(excluded)
    digest["elapsed_seconds"] = report["elapsed_seconds"]
    print(json.dumps(digest, indent=2))


if __name__ == "__main__":
    main()
