"""`--stop-after-node`: run a copy of a workflow that ends right after one node.

GaP has no such option, so the harness builds it from the workflow itself. In a copy,
every edge leaving the named node goes instead to a new node `__stopped__` that ends its
subgraph with the exit value `__stopped__`, and the top level routes that exit to a new
failure end node of the same name. Everything the stop makes unreachable is pruned, so
the copy passes GaP's validation. The agent's own `workflow/` is never touched.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

STOP = "__stopped__"
STOP_SCRIPT = "scripts/__stopped__.py"
_SCRIPT = '''"""Ends the subgraph here: the harness's --stop-after-node."""

from typing import TypedDict

from gap import NodeContext


class Output(TypedDict):
    {field}: str


def run(ctx: NodeContext) -> Output:
    return {{"{field}": "{stop}"}}
'''


def _successors(scope: dict[str, Any], node: str) -> list[str]:
    static = [edge[1] for edge in scope.get("edges") or [] if edge[0] == node]
    routed = list(((scope.get("conditional_edges") or {}).get(node) or {}).get("mapping", {}).values())
    return static + routed


def _redirect(scope: dict[str, Any], node: str, target: str) -> None:
    """Make `target` the only successor of `node` inside one scope."""
    scope["edges"] = [edge for edge in scope.get("edges") or [] if edge[0] != node] + [[node, target]]
    (scope.get("conditional_edges") or {}).pop(node, None)


def _prune(scope: dict[str, Any]) -> set[str]:
    """Drop the nodes of one scope that START can no longer reach; return what is left."""
    reachable, frontier = set(), ["START"]
    while frontier:
        for target in _successors(scope, frontier.pop()):
            if target not in reachable and target != "END":
                reachable.add(target)
                frontier.append(target)
    nodes = scope.get("nodes") or {}
    for name in [name for name in nodes if name not in reachable]:
        del nodes[name]
    scope["edges"] = [edge for edge in scope.get("edges") or []
                      if edge[0] in reachable | {"START"} and edge[1] in reachable | {"END"}]
    conditional = scope.get("conditional_edges") or {}
    for name in [name for name in conditional if name not in reachable]:
        del conditional[name]
    return reachable


def stopping_copy(graph: Path, node: str, destination: Path) -> Path:
    """A copy of `graph` (a workflow directory) that stops after `node`.

    `node` is `<subgraph>.<node>` as reports name it (`align_sg.measure1`), or a
    top-level node (`align`, which stops after that whole subgraph).
    """
    from sim_adapters.episodes import remove_tree

    source = graph if graph.is_dir() else graph.parent
    remove_tree(destination)
    shutil.copytree(source, destination, ignore=shutil.ignore_patterns("__pycache__"))
    for item in [destination, *destination.rglob("*")]:  # frozen workflows are read-only
        item.chmod(item.stat().st_mode | 0o200)
    workflow = json.loads((destination / "workflow.json").read_text())
    top_nodes = workflow.setdefault("nodes", {})
    subgraphs = workflow.setdefault("subgraphs", {})
    top_nodes[STOP] = {"type": "end", "status": "failure"}

    owner, _, inner = node.partition(".")
    if not inner:
        if owner not in top_nodes or owner == STOP:
            raise SystemExit(f"--stop-after-node: no top-level node {owner!r}; they are {sorted(top_nodes)}")
        _redirect(workflow, owner, STOP)
    else:
        scope = subgraphs.get(owner)
        if scope is None or inner not in (scope.get("nodes") or {}):
            known = sorted(f"{name}.{child}" for name, sg in subgraphs.items() for child in sg.get("nodes") or {})
            raise SystemExit(f"--stop-after-node: no node {node!r}; nodes look like {known[:6]}")
        exit_spec = scope.setdefault("exit", {"router_field": None, "success_values": []})
        field = exit_spec.get("router_field")
        if field is None:  # the exit value is the name of the last node, which must be a noop
            scope["nodes"][STOP] = {"type": "noop"}
        else:
            script = destination / STOP_SCRIPT
            script.parent.mkdir(parents=True, exist_ok=True)
            script.write_text(_SCRIPT.format(field=field, stop=STOP))
            scope["nodes"][STOP] = {"type": "script", "script": STOP_SCRIPT}
        _redirect(scope, inner, STOP)
        scope["edges"].append([STOP, "END"])
        exit_spec["success_values"] = [STOP]
        kept = _prune(scope)
        scope["outputs"] = {name: ref for name, ref in (scope.get("outputs") or {}).items()
                            if str((ref or {}).get("$ref", "")).split(".", 1)[0] in kept | {"in"}}
        on_error = scope.get("on_error")
        for name, spec in top_nodes.items():
            if spec.get("type") == "subgraph" and spec.get("ref") == owner:
                mapping = ((workflow.get("conditional_edges") or {}).get(name) or {}).get("mapping") or {}
                failure = mapping.get(on_error) if on_error else None
                _redirect(workflow, name, STOP)
                if failure:  # the subgraph's own error route still goes where it went
                    workflow["edges"].pop()
                    workflow.setdefault("conditional_edges", {})[name] = {
                        "router_field": "exit", "mapping": {STOP: STOP, on_error: failure}}
    reachable = _prune(workflow)
    used, frontier = set(), [spec.get("ref") for name, spec in top_nodes.items() if name in reachable]
    while frontier:  # subgraphs a kept subgraph calls are kept too
        ref = frontier.pop()
        if ref in subgraphs and ref not in used:
            used.add(ref)
            frontier.extend(spec.get("ref") for spec in (subgraphs[ref].get("nodes") or {}).values())
    for name in [name for name in subgraphs if name not in used]:
        del subgraphs[name]
    (destination / "workflow.json").write_text(json.dumps(workflow, indent=1) + "\n")
    return destination


def stopped(trial: dict[str, Any]) -> bool:
    """Whether a graph trial ended at the stop end node (GaP names it in the trial's error)."""
    error = str((trial.get("graph") or {}).get("error") or trial.get("termination_reason") or "")
    return f"end node '{STOP}'" in error
