"""Per-episode evidence that every backend records the same way.

An episode leaves two JSON-lines files beside its GaP trace (or, for a code policy, only
in memory):

    steps.jsonl   one row per control step: {t, wall, action, joint_margin, summary}
    logs.jsonl    every `logging` record a workflow script emitted: {wall, level, logger,
                  message, data}

`summary` is the backend's privileged task summary (object poses, task flags): what
the agent may read in a report to debug, never what a policy observes. Only the
standard library and numpy are imported, so a simulator's own interpreter (the YAM
twin, RoboSimStudio) can record with this module too.

From those two files `node_evidence` derives, per graph node: how many simulator steps
it took, the step and privileged state at each exit, and the log lines it wrote --
using nothing but the node start/finish times GaP already puts in `dag_trace.json`.
"""

from __future__ import annotations

import bisect
import json
import logging
import math
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

STEPS_FILE = "steps.jsonl"
LOGS_FILE = "logs.jsonl"

#: Name fragments of joints left out of joint margins: a closed gripper sits at its stop.
_UNMEASURED_JOINTS = ("finger", "gripper")
#: A joint inside this fraction of its travel from either stop is pinned.
PINNED_MARGIN = 0.02


def plain(value: Any, digits: int = 5) -> Any:
    """JSON-safe and compact: arrays become lists, floats are rounded."""
    if isinstance(value, Mapping):
        return {str(key): plain(item, digits) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item, digits) for item in value]
    if hasattr(value, "tolist"):
        return plain(value.tolist(), digits)
    if isinstance(value, bool) or value is None or isinstance(value, (int, str)):
        return value
    if isinstance(value, float):
        return round(value, digits) if math.isfinite(value) else None
    try:
        return round(float(value), digits)
    except (TypeError, ValueError):
        return str(value)


def joint_margins(positions: Mapping[str, float], limits: Mapping[str, Sequence[float]]) -> dict[str, float]:
    """How far each limited arm joint is from its nearest stop, as a fraction of travel.

    0 is at a stop and 0.5 is mid-range. Gripper and finger joints are left out.
    """
    margins: dict[str, float] = {}
    for name, value in positions.items():
        if name not in limits or any(part in name for part in _UNMEASURED_JOINTS):
            continue
        low, high = (float(bound) for bound in limits[name])
        if high - low <= 1e-9:
            continue
        fraction = (float(value) - low) / (high - low)
        margins[name] = round(min(fraction, 1.0 - fraction), 4)
    return margins


# --- recording -----------------------------------------------------------------


class StepLog:
    """One episode's step rows, kept in memory or appended to a file as they come."""

    def __init__(self, path: Path | None = None):
        self.rows: list[dict[str, Any]] = []
        self.path = path
        self._handle = None
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._handle = path.open("w", buffering=1)

    def add(self, t: int, action: Any, joint_margin: Mapping[str, float], summary: Mapping[str, Any]) -> None:
        row = {"t": int(t), "wall": round(time.time(), 4), "action": plain(action, 4),
               "joint_margin": dict(joint_margin), "summary": plain(summary)}
        if self._handle is not None:
            self._handle.write(json.dumps(row) + "\n")
        else:
            self.rows.append(row)

    def dump(self, path: Path) -> None:
        write_rows(path, self.rows)

    def close(self) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None


class ScriptLogs(logging.Handler):
    """Captures the `logging` records of workflow scripts, and nothing else.

    A record counts when the file that emitted it lies under one of `roots` (the
    workflow directory, the trace's copy of it). Pass structured values with
    `log.info("tilt", extra={"data": {"deg": 28.1}})`; they arrive as `data`.
    """

    def __init__(self, roots: Iterable[Path], path: Path | None = None):
        super().__init__(logging.INFO)
        self.roots = [str(Path(root).resolve()) for root in roots]
        self.rows: list[dict[str, Any]] = []
        self.path = path

    def emit(self, record: logging.LogRecord) -> None:
        try:
            source = str(Path(record.pathname).resolve())
            if not any(source.startswith(root) for root in self.roots):
                return
            row = {"wall": round(record.created, 4), "level": record.levelname, "logger": record.name,
                   "message": record.getMessage()[:500], "data": plain(getattr(record, "data", None))}
            if self.path is not None:
                with self.path.open("a") as handle:
                    handle.write(json.dumps(row) + "\n")
            else:
                self.rows.append(row)
        except Exception:  # a diagnostic must never fail the node that logged it
            pass

    def install(self) -> "ScriptLogs":
        """Let INFO records reach this handler without making any other handler louder."""
        root = logging.getLogger()
        self._restore = (root.level, [(handler, handler.level) for handler in root.handlers])
        previous = root.getEffectiveLevel()
        for handler in root.handlers:
            if handler.level == logging.NOTSET:
                handler.setLevel(previous)
        root.addHandler(self)
        root.setLevel(min(previous, logging.INFO))
        return self

    def remove(self) -> None:
        root = logging.getLogger()
        root.removeHandler(self)
        level, handlers = getattr(self, "_restore", (root.level, []))
        root.setLevel(level)
        for handler, handler_level in handlers:
            handler.setLevel(handler_level)

    def dump(self, path: Path) -> None:
        write_rows(path, self.rows)


def write_rows(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def read_rows(path: Path | None) -> list[dict[str, Any]]:
    if path is None:
        return []
    try:
        lines = Path(path).read_text().splitlines()
    except OSError:
        return []
    rows = []
    for line in lines:
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue  # a torn last line of a killed episode
    return rows


# --- what a report carries ---------------------------------------------------------


def episode_evidence(rows: Sequence[Mapping[str, Any]], trace_steps: int) -> dict[str, Any]:
    """What a trial reports from its steps.

    `joint_margin` is each joint's [tightest, loosest] margin; `pinned_joints` the joints
    that had room and later ran into a stop (an arm that rests on a stop is not pinned by
    leaving it); `trace` the last `trace_steps` rows; `initial`/`final` the first and last
    privileged summaries.
    """
    span: dict[str, list[float]] = {}
    free: set[str] = set()
    pinned: set[str] = set()
    for row in rows:
        for name, margin in (row.get("joint_margin") or {}).items():
            bounds = span.setdefault(name, [margin, margin])
            bounds[0], bounds[1] = min(bounds[0], margin), max(bounds[1], margin)
            if margin >= PINNED_MARGIN:
                free.add(name)
            elif name in free:
                pinned.add(name)
    tail = [{key: value for key, value in row.items() if key != "wall"}
            for row in (rows[-trace_steps:] if trace_steps > 0 else [])]
    return {
        "joint_margin": dict(sorted(span.items(), key=lambda pair: pair[1][0])),
        "pinned_joints": sorted(pinned),
        "trace": tail,
        "initial": rows[0].get("summary") if rows else None,
        "final": rows[-1].get("summary") if rows else None,
    }


def limit_violations(rows: Sequence[Mapping[str, Any]], rule: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Joints that came closer than `rule['min_rad']` to a stop after having been at least that far from it.

    `rule['travel']` maps each joint to its [low, high] range (rad); the step margins are fractions of that travel. A
    joint that starts closer (an arm resting on a stop) is held to the rule from the first step it is clear by
    `rule['arm_rad']` (optional; default min_rad).
    """
    need = float(rule["min_rad"])
    arm = float(rule.get("arm_rad", need))
    clear: set[str] = set()
    worst: dict[str, dict[str, Any]] = {}
    for row in rows:
        for name, frac in (row.get("joint_margin") or {}).items():
            span = rule["travel"].get(name)
            if span is None:
                continue
            rad = float(frac) * (float(span[1]) - float(span[0]))
            if rad >= arm:
                clear.add(name)
            if rad < need and name in clear:
                hit = worst.setdefault(name, {"joint": name, "first_t": row.get("t"), "min_rad": rad})
                hit["min_rad"] = round(min(hit["min_rad"], rad), 4)
    return sorted(worst.values(), key=lambda hit: hit["min_rad"])


def _visits(trace: Path) -> dict[str, list[tuple[float, float]]]:
    """Each node's (start, finish) wall times, one pair per visit, from GaP's event log."""
    try:
        payload = json.loads((trace / "dag_trace.json").read_text())
    except (OSError, ValueError):
        return {}
    open_visits: dict[str, list[float]] = {}
    visits: dict[str, list[tuple[float, float]]] = {}
    for event in payload.get("events", []):
        name, kind = str(event.get("node_name") or ""), event.get("event_type")
        stamp = float(event.get("timestamp") or 0.0)
        if kind == "node_started":
            open_visits.setdefault(name, []).append(stamp)
        elif kind in ("node_finished", "error_recorded") and open_visits.get(name):
            visits.setdefault(name, []).append((open_visits[name].pop(0), stamp))
    for name, starts in open_visits.items():  # a node the episode ended inside
        visits.setdefault(name, []).extend((start, math.inf) for start in starts)
    return visits


def node_evidence(trace: Path, max_visits: int = 3) -> dict[str, dict[str, Any]]:
    """Per node: `sim_steps`, the step and privileged state at each exit, and its log lines."""
    steps = read_rows(trace / STEPS_FILE)
    logs = read_rows(trace / LOGS_FILE)
    walls = [float(row.get("wall") or 0.0) for row in steps]
    log_walls = [float(row.get("wall") or 0.0) for row in logs]

    def row_at(stamp: float) -> Mapping[str, Any] | None:
        index = bisect.bisect_right(walls, stamp) - 1
        return steps[index] if index >= 0 else (steps[0] if steps else None)

    evidence: dict[str, dict[str, Any]] = {}
    for name, pairs in _visits(trace).items():
        sim_steps, boundary, lines = 0, [], []
        for start, finish in pairs:
            entered, left = row_at(start), row_at(finish)
            enter_t = int(entered["t"]) if entered else 0
            exit_t = int(left["t"]) if left else enter_t
            sim_steps += max(0, exit_t - enter_t)
            boundary.append({"enter_t": enter_t, "exit_t": exit_t,
                             "exit_state": {**(left or {}).get("summary", {}),
                                            "joint_margin": (left or {}).get("joint_margin", {})}})
            low, high = bisect.bisect_left(log_walls, start), bisect.bisect_right(log_walls, finish)
            lines.extend({key: value for key, value in row.items() if key != "wall"} for row in logs[low:high])
        row: dict[str, Any] = {"sim_steps": sim_steps if steps else None, "boundary": boundary[-max_visits:]}
        if lines:
            row["logs"] = lines[-20:]
        evidence[name] = row
    return evidence
