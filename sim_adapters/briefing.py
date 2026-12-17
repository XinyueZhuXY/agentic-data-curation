"""Render a measured briefing (a plain dict) as the markdown an agent reads.

Backends measure; this module only formats. Every section is optional: a backend that
does not report a block simply gets no section for it.
"""

from __future__ import annotations

from typing import Any, Mapping

MAX_RENDERED_ROWS = 8  # per kind; rows are sorted by variation, so the tail is jitter
MAX_RENDERED_DIMS = 12


def _round(value: Any, digits: int = 4) -> Any:
    if isinstance(value, list):
        return [_round(item, digits) for item in value]
    return round(value, digits) if isinstance(value, float) else value


def _render_control(digest: Mapping[str, Any], out: list[str]) -> None:
    out += ["## How one action becomes motion", ""]
    if not digest:
        out += ["The adapter does not describe its controller; measure it before tuning gains.", ""]
        return
    for key in ("controller", "control_delta", "control_freq_hz", "sim_steps_per_action"):
        if key in digest:
            out.append(f"- `{key}`: {digest[key]}")
    if "output_range_per_action" in digest:
        out.append(f"- full-scale action per step: `{_round(digest['output_range_per_action'][1])}`")
    if digest.get("kp"):
        out.append(f"- `kp`: {_round(digest['kp'])}")
    if "max_steady_push_newtons" in digest:
        out.append(f"- bounded steady push: **{digest['max_steady_push_newtons']:.1f} N**")
    for key in ("law", "gripper", "coupling"):
        if digest.get(key):
            out += ["", digest[key]]
    out.append("")


def _render_success(digest: Mapping[str, Any], out: list[str]) -> None:
    out += ["## What counts as success", ""]
    if not digest:
        out += ["The adapter does not expand its success predicate; read it before optimizing.", ""]
        return
    out += [f"`{digest.get('source', 'native predicate')}`: **{digest.get('predicate', '')}**", ""]
    terms = {name: text for name, text in (digest.get("terms") or {}).items() if text}  # a task may define none
    for name, text in terms.items():
        out.append(f"- **{name}** — {text}")
    if terms and digest.get("note"):
        out.append("")
    if digest.get("note"):
        out.append(digest["note"])
    out.append("")


def _render_graph_runtime(digest: Mapping[str, Any], out: list[str]) -> None:
    if not any(digest.get(key) for key in ("pose_contract", "tools", "checkpoints")):
        return
    out += ["## GAP runtime contract", "",
            "These are adapter-specific public contracts. Treat them as measured "
            "capabilities, not suggestions inferred from tool names.", ""]
    for line in digest.get("pose_contract") or []:
        out.append(f"- {line}")
    tools = digest.get("tools") or {}
    if tools:
        out += ["", "### Tool capability matrix", "", "| tool | status / contract |",
                "| --- | --- |"]
        out += [f"| `{name}` | {status} |" for name, status in tools.items()]
    checks = digest.get("checkpoints") or []
    if checks:
        out += ["", "### Checkpoint boundary", ""]
        out += [f"- {line}" for line in checks]
    out.append("")


KIND_TITLES = {
    "position": "Positions (metres)",
    "orientation": "Orientations (radians)",
    "joint": "Joints",
    "other": "Everything else (mixed units)",
}


def _render_reset(digest: Mapping[str, Any], out: list[str]) -> None:
    out += ["## What the reset distribution randomizes", ""]
    randomized = digest.get("randomized") or {}
    folded = digest.get("duplicate_names_folded") or 0
    out += [f"Measured over {digest.get('num_seeds')} development seeds. "
            f"{len(randomized)} distinct quantities vary"
            + (f" ({folded} further state names carry a value already listed here)" if folded else "")
            + "; everything else is fixed.", ""]
    shown = 0
    for kind, title in KIND_TITLES.items():
        rows = [(key, entry) for key, entry in randomized.items()
                if entry.get("kind") == kind and len(entry["min"]) <= MAX_RENDERED_DIMS]
        if not rows:
            continue
        rows = rows[:MAX_RENDERED_ROWS]
        shown += len(rows)
        out += [f"**{title}**", ""]
        if kind == "orientation":
            # min/max over rotation components is exactly the misleading number this
            # section exists to avoid, so orientations report only the angle.
            out += ["| quantity | largest angle between two resets (rad) |", "| --- | --- |"]
            out += [f"| `{key}` | {entry['variation']:.3f} |" for key, entry in rows]
        else:
            out += ["| quantity | variation | min | max |", "| --- | --- | --- | --- |"]
            out += [f"| `{key}` | {entry['variation']:.3f} | {_round(entry['min'], 3)} | "
                    f"{_round(entry['max'], 3)} |" for key, entry in rows]
        out.append("")
    if len(randomized) > shown:
        out += [f"({len(randomized) - shown} further rows, and every fixed quantity, are in "
                "`briefing.json`.)", ""]
    _render_anchored(digest, out)
    out += [digest.get("note", ""), ""]


def _render_anchored(digest: Mapping[str, Any], out: list[str]) -> None:
    """The same randomized positions, measured from the origins the adapter named."""
    for label, frame in (digest.get("anchored") or {}).items():
        out += [f"**Distance from `{label}`** (body `{frame['body']}` at "
                f"`{_round(frame['origin_world'], 3)}`"
                + (", which itself moves between resets" if frame.get("origin_moves") else "")
                + ")", ""]
        if frame.get("note"):
            out += [frame["note"], ""]
        columns = list(next(iter(frame["quantities"].values())))
        out += ["| quantity | " + " | ".join(f"{name} (min .. max)" for name in columns) + " |",
                "| --- |" + " --- |" * len(columns)]
        for key, components in list(frame["quantities"].items())[:MAX_RENDERED_ROWS]:
            cells = " | ".join(f"{components[name][0]:.3f} .. {components[name][1]:.3f}"
                               for name in columns)
            out.append(f"| `{key}` | {cells} |")
        out.append("")


def _render_embodiment(digest: Mapping[str, Any], out: list[str]) -> None:
    robots = digest.get("robots") or {}
    if not robots:
        return
    out += ["## What you are commanding", "", digest.get("note", ""), ""]
    for name, entry in robots.items():
        joints = entry.get("joints") or []
        header = f"### `{name}` — {entry.get('model', 'unknown model')}"
        if entry.get("base_body"):
            header += f", based at `{entry['base_body']}`"
        out += [header, ""]
        rest, null = entry.get("rest_qpos") or [], entry.get("nullspace_qpos") or []
        columns = ["joint", "hard stops (rad)"]
        if rest:
            columns.append("starts at")
        if null:
            columns.append("null-space posture")
        out += ["| " + " | ".join(columns) + " |", "|" + " --- |" * len(columns)]
        for index, joint in enumerate(joints):
            low, high = joint["range_rad"]
            cells = [f"`{joint['name']}`", f"{low:.3f} .. {high:.3f}"]
            if rest:
                cells.append(f"{rest[index]:.3f}" if index < len(rest) else "")
            if null:
                cells.append(f"{null[index]:.3f}" if index < len(null) else "")
            out.append("| " + " | ".join(cells) + " |")
        out.append("")


def _render_determinism(digest: Mapping[str, Any], out: list[str]) -> None:
    out += ["## Is the evaluation repeatable", ""]
    verdict = "**Yes — bit-identical.**" if digest.get("deterministic") else "**No.**"
    out += [f"{verdict} Two identical action sequences over "
            f"{len(digest.get('seeds', []))} seeds differed by at most "
            f"`{digest.get('max_state_difference')}` in final state.", "",
            digest.get("implication", ""), ""]


def _extent(geom: Mapping[str, Any], key: str) -> str:
    """Either a fixed vector or the `min .. max` it takes across resets."""
    if f"{key}_range" not in geom:
        return f"`{_round(geom[key], 4)}`"
    low, high = geom[f"{key}_range"]
    return f"`{_round(low, 4)}` .. `{_round(high, 4)}`"


def _render_kinematics(digest: Mapping[str, Any], out: list[str]) -> None:
    bodies = digest.get("bodies") or {}
    if not bodies:
        return
    sampled = digest.get("sampled_seeds") or []
    out += ["## Model geometry", "",
            f"{digest.get('frame', '')}. `half_extent` is {digest.get('half_extent', '')}. "
            "The state mapping gives world poses but never sizes, so these are the numbers "
            "you would otherwise have to measure yourself."]
    if sampled:
        out.append(f"Measured over {len(sampled)} resets, so anything the task resamples per "
                   "episode is shown as a range instead of a constant.")
    out.append("")
    if digest.get("omitted_note"):
        out += [digest["omitted_note"], ""]
    if digest.get("varies_note"):
        out += [f"**{digest['varies_note']}**", ""]
    simple: list[str] = []
    for name, entry in bodies.items():
        low, high = entry["local_aabb"]
        if not any(low) and not any(high):
            continue  # a body with no extent (an infinite plane, a pure frame) sizes nothing
        geoms = entry["geoms"]
        if len(geoms) == 1 and not entry.get("varies_across_resets"):
            # One geom is its own body-frame bound, so a section per body would repeat
            # the same three numbers under two headings.
            geom = geoms[0]
            # Both names, always. `contacts` and `available_names` report the geom, the
            # state mapping reports the body, and they are routinely spelt differently
            # (`gripper0_hand_collision` sits on `gripper0_right_gripper`). A reader who
            # looks up the name one table gave them has to find it in the other.
            simple.append(f"| `{geom['name']}` | `{name}` | `{entry['parent']}` | {geom['type']} | "
                          f"{_extent(geom, 'half_extent')} | {_extent(geom, 'pos')} |")
            continue
        flag = "  — **resampled every episode**" if entry.get("varies_across_resets") else ""
        out += [f"### `{name}`  (parent `{entry['parent']}`){flag}",
                f"body-frame bounds `{_round(low, 4)}` .. `{_round(high, 4)}`"
                + (" (union over samples)" if entry.get("varies_across_resets") else ""), ""]
        out += ["| geom | type | half extent | pos in body frame |", "| --- | --- | --- | --- |"]
        for geom in geoms:
            out.append(f"| `{geom['name']}` | {geom['type']} | {_extent(geom, 'half_extent')} "
                       f"| {_extent(geom, 'pos')} |")
        out.append("")
    if simple:
        out += ["### Single-geom bodies", "",
                "The `geom` column is the name `contacts` and `available_names.geoms` use; "
                "the `body` column is the name `state['bodies']` uses. Look a name up under "
                "whichever column you got it from.", "",
                "| geom | body | parent | type | half extent | pos in body frame |",
                "| --- | --- | --- | --- | --- | --- |", *simple, ""]


def render(briefing: Mapping[str, Any]) -> str:
    out = [f"# Task briefing: {briefing.get('task')}", "",
           f"Environment `{briefing.get('environment')}`. Every number below was measured "
           "from the installed simulator, not asserted. It is fixed "
           "for this task, so treat it as given and spend your time on the policy.", ""]
    _render_control(briefing.get("control") or {}, out)
    _render_success(briefing.get("success") or {}, out)
    _render_graph_runtime(briefing.get("graph_runtime") or {}, out)
    _render_embodiment(briefing.get("embodiment") or {}, out)
    _render_reset(briefing.get("reset_distribution") or {}, out)
    if briefing.get("determinism"):
        _render_determinism(briefing["determinism"], out)
    _render_kinematics(briefing.get("kinematics") or {}, out)
    return "\n".join(out).rstrip() + "\n"




PARTS = {
    "control": _render_control,
    "success": _render_success,
    "graph_runtime": _render_graph_runtime,
    "embodiment": _render_embodiment,
    "reset_distribution": _render_reset,
    "determinism": _render_determinism,
    "kinematics": _render_kinematics,
}


def part(briefing: Mapping[str, Any] | None, key: str) -> str:
    """One section of `render(briefing)`, without its `## ` heading ("" when the briefing has no such block).

    `graph_runtime` keeps its `### ` sub-headings. The text is the same `render` writes to `briefing.md`."""
    digest = (briefing or {}).get(key)
    if not digest:
        return ""
    out: list[str] = []
    PARTS[key](digest, out)
    lines = out[1:] if out and out[0].startswith("## ") else out
    return "\n".join(lines).strip()
