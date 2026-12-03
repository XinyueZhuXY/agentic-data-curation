"""Graph-native evidence for rollout reports: trace summaries, aggregate analysis, lint."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Mapping

from sim_adapters.evidence import node_evidence


def tally(items: Any) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in items:
        counts[str(item)] = counts.get(str(item), 0) + 1
    return dict(sorted(counts.items(), key=lambda pair: (-pair[1], pair[0])))


def _bounded_json_file(path: Path, max_bytes: int = 24_000) -> Any:
    """Read one trace JSON value without letting a large asset flood the report."""
    try:
        if path.stat().st_size > max_bytes:
            return {"omitted": True, "reason": "output exceeds report limit",
                    "bytes": path.stat().st_size, "path": str(path)}
        return json.loads(path.read_text())
    except (OSError, ValueError) as error:
        return {"unreadable": f"{type(error).__name__}: {error}", "path": str(path)}


def graph_trace_summary(trace_path: str | None) -> dict[str, Any] | None:
    """One row per visited node: status, visits, time, error, output, and the harness's
    evidence for it (simulator steps, privileged state at exit, script log lines)."""
    if not trace_path:
        return None
    root = Path(trace_path)
    try:
        payload = json.loads((root / "dag_trace.json").read_text())
    except (OSError, ValueError) as error:
        return {"trace_path": str(root), "error": f"{type(error).__name__}: {error}"}

    outputs: dict[str, Any] = {}
    errors: dict[str, list[str]] = {}
    for event in payload.get("events", []):
        node = str(event.get("node_name") or "")
        detail = event.get("detail") or {}
        if event.get("event_type") == "output_recorded" and "output" in detail:
            outputs[node] = detail["output"]
        elif event.get("event_type") == "error_recorded":
            errors.setdefault(node, []).append(str(detail.get("error") or "error"))
    evidence = node_evidence(root)

    nodes = []
    for raw in payload.get("nodes", []):
        if not raw.get("visits") and raw.get("status") in (None, "pending", "skipped"):
            continue
        name = str(raw.get("name") or "")
        row = {key: raw.get(key) for key in (
            "name", "node_type", "status", "visits", "duration_ms",
            "total_duration_ms", "started_at", "finished_at", "error_message",
            "condition_result",
        )}
        output_path = root / "node_data" / name / "output.json"
        if output_path.is_file():
            row["output"] = _bounded_json_file(output_path)
        elif name in outputs:
            row["output"] = outputs[name]
        if errors.get(name):
            row["errors"] = errors[name][-20:]
        row.update(evidence.get(name, {}))
        nodes.append(row)
    logs = [{"node": row["name"], **line} for row in nodes for line in row.get("logs", [])]
    return {
        "trace_path": str(root),
        "nodes": nodes,
        "logs": logs[-100:],
    }


def _flatten_numbers(value: Any, prefix: str = "", limit: int = 100) -> dict[str, float]:
    out: dict[str, float] = {}
    def visit(item: Any, path: str) -> None:
        if len(out) >= limit:
            return
        if isinstance(item, bool):
            return
        if isinstance(item, (int, float)):
            out[path] = float(item)
        elif isinstance(item, Mapping):
            for key, child in item.items():
                visit(child, f"{path}.{key}" if path else str(key))
        elif isinstance(item, list):
            for index, child in enumerate(item[:12]):
                visit(child, f"{path}[{index}]")
    visit(value, prefix)
    return out


def _trial_graph_signals(trial: Mapping[str, Any]) -> dict[str, float]:
    """Every number a trial's nodes produced: outputs, privileged state at exit, logged data."""
    summary = ((trial.get("graph") or {}).get("trace_summary") or {})
    signals: dict[str, float] = {}
    for node in summary.get("nodes") or []:
        name = str(node.get("name") or "")
        signals.update(_flatten_numbers(node.get("output"), f"{name}.output"))
        for line in node.get("logs") or []:
            signals.update(_flatten_numbers(line.get("data"), f"{name}.log.{line.get('message', '')[:40]}"))
        visits = node.get("boundary") or []
        if visits:
            signals.update(_flatten_numbers(visits[-1].get("exit_state"), f"{name}.exit_state"))
    return signals


def _failed(node: Mapping[str, Any]) -> bool:
    return bool(node.get("status") == "error" or node.get("error_message") or node.get("errors"))


def _terminal_node(trial: Mapping[str, Any], nodes: list[Mapping[str, Any]]) -> str:
    visited = [node for node in nodes if int(node.get("visits") or 0) > 0]
    if not visited:
        return str(trial.get("termination_reason") or "unknown")
    last = max(enumerate(visited), key=lambda pair: (
        float(pair[1].get("finished_at") or pair[1].get("started_at") or 0.0), pair[0]))[1]
    return str(last.get("name") or "unknown")


def graph_analysis(trials: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate the per-trial node evidence over a run."""
    per_node: dict[str, dict[str, Any]] = {}
    per_subgraph: dict[str, dict[str, Any]] = {}
    checkpoint_failures: list[str] = []
    failure_shapes: list[str] = []
    failure_logs: list[str] = []
    terminal_failure_nodes: list[str] = []
    for trial in trials:
        nodes = (((trial.get("graph") or {}).get("trace_summary") or {}).get("nodes") or [])
        failed_nodes = []
        for subgraph in {str(node.get("name") or "").partition(".")[0] for node in nodes if "." in str(node.get("name"))}:
            row = per_subgraph.setdefault(subgraph, {"episodes_reached": 0, "episodes_error": 0, "sim_steps": 0})
            members = [node for node in nodes if str(node.get("name")).startswith(subgraph + ".")]
            row["episodes_reached"] += 1
            row["episodes_error"] += int(any(_failed(node) for node in members))
            row["sim_steps"] += sum(int(node.get("sim_steps") or 0) for node in members)
        for node in nodes:
            name = str(node.get("name") or "")
            row = per_node.setdefault(name, {"episodes_reached": 0, "episodes_error": 0, "visits": 0,
                                             "sim_steps": 0, "duration_ms": 0.0})
            row["episodes_reached"] += 1
            row["visits"] += int(node.get("visits") or 0)
            row["sim_steps"] += int(node.get("sim_steps") or 0)
            row["duration_ms"] += float(node.get("total_duration_ms") or node.get("duration_ms") or 0.0)
            if _failed(node):
                row["episodes_error"] += 1
                failed_nodes.append(name)
            if not trial.get("success"):
                failure_logs.extend(f"{name}: {line.get('message', '')[:80]}" for line in node.get("logs") or [])
        if not trial.get("success"):
            failure_shapes.append("|".join(failed_nodes) or str(trial.get("termination_reason")))
            terminal_failure_nodes.append(_terminal_node(trial, nodes))
        for checkpoint in (trial.get("graph") or {}).get("checkpoints") or []:
            if not checkpoint.get("passed", False):
                checkpoint_failures.append(f"{checkpoint.get('subgraph', '')}:{checkpoint.get('name', '')}")

    count = max(1, len(trials))
    for row in per_node.values():
        visits = max(1, row["visits"])
        row["reach_rate"] = round(row["episodes_reached"] / count, 4)
        row["mean_steps_per_visit"] = round(row["sim_steps"] / visits, 2)
        row["mean_duration_ms_per_visit"] = round(row["duration_ms"] / visits, 2)
        row["duration_ms"] = round(row["duration_ms"], 2)
    for row in per_subgraph.values():
        row["reach_rate"] = round(row["episodes_reached"] / count, 4)

    successes = [trial for trial in trials if trial.get("success")]
    failures = [trial for trial in trials if not trial.get("success")]
    paired: dict[str, Any] | None = None
    if successes and failures:
        good, bad = successes[0], failures[0]
        good_signals, bad_signals = _trial_graph_signals(good), _trial_graph_signals(bad)
        paired = {
            "success_seed": good["seed"],
            "failure_seed": bad["seed"],
            "numeric_signal_deltas_failure_minus_success": {
                key: round(bad_signals[key] - good_signals[key], 8)
                for key in sorted(set(good_signals) & set(bad_signals))
                if abs(bad_signals[key] - good_signals[key]) > 1e-12
            },
            "success_nodes": ((good.get("graph") or {}).get("trace_summary") or {}).get("nodes", []),
            "failure_nodes": ((bad.get("graph") or {}).get("trace_summary") or {}).get("nodes", []),
        }

    return {
        "per_node": dict(sorted(per_node.items())),
        "per_subgraph": dict(sorted(per_subgraph.items())),
        "failure_clusters": tally(failure_shapes),
        "by_terminal_node": tally(terminal_failure_nodes),
        "checkpoint_failures": tally(checkpoint_failures),
        "failure_logs": tally(failure_logs),
        "paired_success_failure": paired,
    }



def graph_lint(graph: Path) -> dict[str, Any]:
    """Report missing failure exits and conditional cycles without retry budgets."""
    path = graph / "workflow.json" if graph.is_dir() else graph
    raw = json.loads(path.read_text())
    failure_ends = sorted(
        name for name, node in (raw.get("nodes") or {}).items()
        if node.get("type") == "end" and node.get("status") == "failure"
    )
    bounded_nodes: list[str] = []
    unbounded_cycles: list[dict[str, Any]] = []

    scopes = [("<workflow>", raw)]
    scopes.extend((name, sg) for name, sg in (raw.get("subgraphs") or {}).items())
    for scope_name, scope in scopes:
        nodes = scope.get("nodes") or {}
        for name, node in nodes.items():
            if node.get("max_visits") is not None:
                bounded_nodes.append(
                    f"{scope_name}.{name}" if scope_name != "<workflow>" else name
                )
        adjacency: dict[str, list[str]] = {name: [] for name in nodes}
        for src, dst in scope.get("edges") or []:
            if src in adjacency and dst in nodes:
                adjacency[src].append(dst)
        for src, spec in (scope.get("conditional_edges") or {}).items():
            if src in adjacency:
                adjacency[src].extend(
                    dst for dst in (spec.get("mapping") or {}).values() if dst in nodes
                )
        active: list[str] = []
        complete: set[str] = set()
        seen_cycles: set[tuple[str, ...]] = set()

        def visit(name: str) -> None:
            if name in active:
                cycle = tuple(active[active.index(name):] + [name])
                if cycle not in seen_cycles:
                    seen_cycles.add(cycle)
                    members = sorted(set(cycle))
                    if not any(nodes[item].get("max_visits") is not None for item in members):
                        unbounded_cycles.append({"scope": scope_name, "nodes": members})
                return
            if name in complete:
                return
            active.append(name)
            for target in adjacency.get(name, []):
                visit(target)
            active.pop()
            complete.add(name)

        for name in nodes:
            visit(name)

    warnings: list[str] = []
    if not failure_ends:
        warnings.append("workflow has no top-level failure end node")
    if unbounded_cycles:
        warnings.append("conditional cycle has no node with max_visits retry budget")
    return {
        "failure_end_nodes": failure_ends,
        "bounded_retry_nodes": sorted(bounded_nodes),
        "unbounded_cycles": unbounded_cycles,
        "warnings": warnings,
    }


def summary_trial(trial: Mapping[str, Any]) -> dict[str, Any]:
    """Keep rerunnable seed evidence while dropping bulky per-node payloads."""
    keys = (
        "seed", "success", "steps", "reward", "termination_reason",
        "close_kind", "joint_margin", "pinned_joints", "initial", "final", "video",
    )
    # Code-policy events and graph script logs are compact, and are what an author asked to record.
    row = {key: trial.get(key) for key in keys}
    row["events"] = (trial.get("events") or [])[-20:]
    if trial.get("perception_perturbation") is not None:
        row["perception_perturbation"] = trial["perception_perturbation"]
    if "graph" not in trial:
        # A code trial has no node payloads; its failure trace is the compact evidence.
        row["trace"] = trial.get("trace")
        return row
    graph = trial.get("graph") or {}
    row["graph"] = {
        key: graph.get(key)
        for key in (
            "exit_status", "execution_success", "duration_seconds",
            "trace_path", "trace_level", "error",
        )
    }
    return row


def slim_trace(path: str | None) -> int:
    """Delete one trace's camera images and arrays (`assets/` folders); keep every JSON file.

    Returns the bytes freed. Images are most of a vision trace (tens of MB a seed), and
    the JSON -- inputs, outputs, tool calls, steps, logs -- is what a report reads.
    """
    if not path or not Path(path).is_dir():
        return 0
    freed = 0
    for assets in Path(path).glob("node_data/**/assets"):
        for item in assets.rglob("*"):
            if item.is_file():
                freed += item.stat().st_size
        assets.chmod(0o755)
        shutil.rmtree(assets, ignore_errors=True)
    return freed


def settle_trace(trace_path: str | None, success: bool, level: str) -> tuple[str | None, dict[str, Any] | None]:
    """Apply `--trace-level` to one finished episode's trace: (kept path, failure context).

    full keeps the trace whole; summary keeps its JSON and, for a failure, its images;
    none deletes it, keeping only the failure context the report needs.
    """
    if not trace_path:
        return None, None
    context = None if success else graph_failure_context(trace_path)
    if level == "none":
        from sim_adapters.episodes import remove_tree
        remove_tree(Path(trace_path))
        return None, context
    if level == "summary" and success:
        slim_trace(trace_path)
    return trace_path, context


def graph_failure_context(trace_path: str | None, max_nodes: int = 6) -> dict[str, Any] | None:
    """Compact node-level evidence from the trace already produced by this sweep."""
    if not trace_path:
        return None
    root = Path(trace_path)
    summary = graph_trace_summary(trace_path)
    if not summary or summary.get("error"):
        return summary
    visited = list(summary.get("nodes") or [])
    visited.sort(key=lambda node: (node.get("finished_at") or node.get("started_at") or 0.0))
    selected = visited[-max(1, int(max_nodes)):]
    rows = []
    for node in selected:
        row = {key: node.get(key) for key in
               ("name", "status", "visits", "sim_steps", "duration_ms",
                "error_message", "errors", "condition_result", "output", "boundary", "logs")}
        rows.append(row)
    failed = [row["name"] for row in rows
              if (row.get("status") == "error" or row.get("error_message")
                  or row.get("errors"))]
    return {"trace_path": str(root), "failed_nodes": failed, "last_nodes": rows}
