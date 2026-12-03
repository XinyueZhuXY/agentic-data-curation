"""Compile per-stage physical goals into the compared-features contract (used when a task file has stages with
``semantic_goal`` relations and no explicit ``ood_localization``).

Task authors describe outcomes (held, supported, contained, opened, ...). This module expands those typed
relations into the feature list that features.py compiles. Unknown relations fail closed.
"""

from __future__ import annotations

import re
from typing import Any, Mapping


_CALL = re.compile(r"^([a-z][a-z0-9_]*)\(([^()]*)\)$")

# Public relation vocabulary.  Task files may compose these relations, but may not invent
# low-level feature operators or silently introduce a misspelled relation/entity.
_RELATION_ARITIES = {
    "closed": {1, 2},
    "closed_with_payload": {3},
    "closed_with_tool": {3},
    "contained_in": {2},
    "cooked_on": {3},
    "held": {2},
    "lifted_payload": {2},
    "lifted_tool": {2},
    "opened": {1, 2},
    "placed_payload": {3},
    "placed_tool": {3},
    "released_payload": {4},
    "released_tool": {4},
    "securely_held": {2},
    "securely_held_container": {3},
    "securely_held_payload": {2},
    "securely_held_tool": {3},
    "served_at": {2},
    "supported_on": {2},
    "switched_off": {2},
    "switched_on": {2},
}


def _call(text: str) -> tuple[str, tuple[str, ...]]:
    match = _CALL.fullmatch(text.strip())
    if not match:
        raise ValueError(f"invalid semantic relation {text!r}")
    args = tuple(value.strip() for value in match.group(2).split(",") if value.strip())
    return match.group(1), args


def _validate_relation(text: str, entities: set[str]) -> tuple[str, tuple[str, ...]]:
    name, args = _call(text)
    arities = _RELATION_ARITIES.get(name)
    if arities is None:
        raise ValueError(f"unknown semantic relation {name!r} in {text!r}")
    if len(args) not in arities:
        expected = "/".join(str(value) for value in sorted(arities))
        raise ValueError(
            f"semantic relation {name!r} expects {expected} entities, got {len(args)}"
        )
    unknown = sorted(set(args) - entities)
    if unknown:
        raise ValueError(f"semantic relation {text!r} references unknown entities {unknown}")
    return name, args


def validate_semantic_task(task: Mapping[str, Any]) -> None:
    """Validate the small author-facing contract before producing numeric feature IR."""

    entities = set(task.get("semantic_entities", {}))
    if not entities:
        raise ValueError("semantic_entities must not be empty")
    _gripper(task)
    stage_ids = [str(row.get("id", "")) for row in task.get("stages", [])]
    if not stage_ids or any(not value for value in stage_ids):
        raise ValueError("every stage must have a non-empty id")
    if len(stage_ids) != len(set(stage_ids)):
        raise ValueError("stage ids must be unique")

    seen: set[str] = set()
    for row in task["stages"]:
        stage = str(row["id"])
        goal = row.get("semantic_goal", {})
        establishes = goal.get("establishes", [])
        if not establishes:
            raise ValueError(f"stage {stage!r} must establish at least one relation")
        for field in ("establishes", "maintains", "verifies"):
            for relation in goal.get(field, []):
                _validate_relation(str(relation), entities)
        for upstream in goal.get("validates", []):
            if str(upstream) not in seen:
                raise ValueError(
                    f"stage {stage!r} validates {upstream!r}, which is not an earlier stage"
                )
        for monitor in goal.get("monitors", []):
            _validate_relation(str(monitor.get("relation", "")), entities)
            if monitor.get("until"):
                _validate_relation(str(monitor["until"]), entities)
        seen.add(stage)


def _pose(name: str, subject: str, target: str, *, milestone: bool = True,
          components: list[str] | None = None) -> dict[str, Any]:
    row: dict[str, Any] = {
        "name": name, "relation": "relative_pose", "subject": subject, "target": target,
    }
    if not milestone:
        row["milestone"] = False
    if components is not None:
        row["components"] = components
    return row


def _scalar(name: str, source: str, floor: float, *, milestone: bool = True,
            saturate: Mapping[str, float] | None = None) -> dict[str, Any]:
    row: dict[str, Any] = {
        "name": name, "relation": "scalar", "source": source, "scale_floor": floor,
    }
    if not milestone:
        row["milestone"] = False
    if saturate:
        row["saturate"] = dict(saturate)
    return row


def _boolean(name: str, source: str, *, milestone: bool = True) -> dict[str, Any]:
    row: dict[str, Any] = {"name": name, "relation": "boolean", "source": source}
    if not milestone:
        row["milestone"] = False
    return row


def _distance(name: str, subject: str, target: str, *, milestone: bool = False):
    row = {
        "name": name, "relation": "distance", "subject": subject, "target": target,
        "scale_floor": 0.01,
    }
    if not milestone:
        row["milestone"] = False
    return row


def _signal(entity: str, fact: str, target: str | None = None) -> str:
    return ".".join(value for value in (entity, fact, target) if value)


def _gripper(task: Mapping[str, Any]) -> str:
    matches = [name for name, spec in task.get("semantic_entities", {}).items()
               if spec.get("role") == "end_effector"]
    if len(matches) != 1:
        raise ValueError(f"expected one end_effector entity, found {matches}")
    return matches[0]


def _entity_goal(task: Mapping[str, Any], entity: str, goal: str) -> Mapping[str, float]:
    spec = task.get("semantic_entities", {}).get(entity, {})
    value = spec.get("localization_goals", {}).get(goal)
    if not isinstance(value, Mapping) or not value:
        raise ValueError(f"entity {entity!r} has no localization_goals.{goal}")
    return value


def _joint_floor(task: Mapping[str, Any], entity: str) -> float:
    spec = task.get("semantic_entities", {}).get(entity, {})
    if "joint_scale_floor" in spec:
        return float(spec["joint_scale_floor"])
    return 0.035 if spec.get("role") == "articulated_control" else 0.01


def _held(obj: str, gripper: str, *, handle: str | None = None) -> list[dict[str, Any]]:
    rows = [
        _pose(f"{obj}_in_{gripper}", obj, gripper),
        _scalar("gripper_open", _signal(gripper, "opening"), 5.0),
        _boolean(f"{obj}_grasped", _signal(obj, "held")),
        _boolean("left_finger_contact", _signal(obj, "left_contact")),
        _boolean("right_finger_contact", _signal(obj, "right_contact")),
    ]
    if handle is not None:
        rows.extend([
            _boolean("left_handle_contact", _signal(handle, "left_contact")),
            _boolean("right_handle_contact", _signal(handle, "right_contact")),
        ])
    return rows


def _future_destination(parsed: list[list[tuple[str, tuple[str, ...]]]], index: int,
                        obj: str) -> str:
    destination_relations = {
        "placed_payload", "placed_tool", "released_payload", "released_tool",
        "supported_on", "contained_in", "served_at",
    }
    for goals in parsed[index + 1:]:
        for name, args in goals:
            if name in destination_relations and args and args[0] == obj and len(args) >= 2:
                return args[1]
    raise ValueError(f"cannot infer a future destination for {obj!r}")


def _articulated(task: Mapping[str, Any], entity: str, gripper: str, goal: str,
                 *, include_opening: bool, include_state: bool) -> list[dict[str, Any]]:
    rows = [_pose(f"{gripper}_in_{entity}", gripper, entity, milestone=False)]
    opening_after_joint = bool(task["semantic_entities"][entity].get(
        "opening_after_joint", False))
    if include_opening and not opening_after_joint:
        rows.append(_scalar("gripper_open", _signal(gripper, "opening"), 5.0,
                            milestone=False))
    rows.append(_scalar(f"{entity}_joint", _signal(entity, "joint"),
                        _joint_floor(task, entity), saturate=_entity_goal(task, entity, goal)))
    if include_opening and opening_after_joint:
        rows.append(_scalar("gripper_open", _signal(gripper, "opening"), 5.0,
                            milestone=False))
    if include_state:
        rows.append(_boolean(f"{entity}_{goal}", _signal(entity, goal)))
    return rows


def _stage_features(task: Mapping[str, Any], index: int,
                    parsed: list[list[tuple[str, tuple[str, ...]]]]) -> tuple[str, list[dict[str, Any]]]:
    goals = parsed[index]
    if not goals:
        raise ValueError(f"stage {task['stages'][index]['id']!r} has no establishes relation")
    names = {name for name, _ in goals}
    gripper = _gripper(task)
    goal = task["stages"][index].get("semantic_goal", {})
    maintains = [
        _call(value)
        for field in ("maintains", "verifies")
        for value in goal.get(field, [])
    ]

    # Articulated fixtures.
    opened = next((args for name, args in goals if name == "opened"), None)
    if opened is not None:
        entity = opened[0]
        entity_spec = task["semantic_entities"][entity]
        role = entity_spec.get("role")
        rows = _articulated(task, entity, gripper, "opened",
                            include_opening=bool(entity_spec.get(
                                "observe_gripper_open", role == "articulated_container")),
                            include_state=(_signal(entity, "opened") in
                                           task.get("physical_signals", [])))
        for relation, args in sorted(maintains, key=lambda row: row[0] != "opened"):
            if relation == "supported_on":
                rows.append(_boolean(f"{args[0]}_supported", _signal(args[0], "supported", args[1]),
                                     milestone=False))
            elif relation == "opened":
                rows.append(_boolean(f"{args[0]}_opened", _signal(args[0], "opened"),
                                     milestone=False))
        return "articulated", rows

    # Grasp / lift families.
    held_goal = next(((name, args) for name, args in goals if name.startswith("securely_held")), None)
    if held_goal is not None:
        name, args = held_goal
        obj = args[0]
        handle = args[2] if name == "securely_held_tool" else None
        rows = _held(obj, gripper, handle=handle)
        source = task["semantic_entities"].get(obj, {}).get("source_container")
        if source:
            rows.insert(1, _pose(f"{obj}_in_{source}", obj, source, milestone=False))
        previous_establishes = set(parsed[index - 1]) if index else set()
        for relation, relation_args in maintains:
            if relation == "supported_on" and (relation, relation_args) in previous_establishes:
                rows.insert(1, _pose(f"{relation_args[0]}_in_{relation_args[1]}",
                                     relation_args[0], relation_args[1]))
                rows.append(_boolean(f"{relation_args[0]}_supported",
                                     _signal(relation_args[0], "supported", relation_args[1])))
        return "held", rows

    lifted = next(((name, args) for name, args in goals if name in {"lifted_payload", "lifted_tool"}), None)
    if lifted is not None:
        name, args = lifted
        obj = args[0]
        destination = _future_destination(parsed, index, obj)
        rows = _held(obj, gripper, handle=(None if name == "lifted_payload" else
                                           task["semantic_entities"].get(obj, {}).get("grasp_region")))
        target = _pose(f"{obj}_in_{destination}", obj, destination,
                       components=["z", "rotation"] if name == "lifted_payload" else None)
        rows = [target] + rows if name == "lifted_payload" else rows + [target]
        return "lifted", rows

    # Cleanup placement/release families.
    placed = next(((name, args) for name, args in goals
                   if name in {"placed_payload", "placed_tool"}), None)
    if placed is not None:
        name, args = placed
        obj, target = args[:2]
        rows = [_pose(f"{obj}_in_{target}", obj, target),
                _pose(f"{obj}_in_{gripper}", obj, gripper)]
        if name == "placed_payload":
            rows.extend([
                _scalar(f"{target}_joint", _signal(target, "joint"), _joint_floor(task, target)),
                _scalar("gripper_open", _signal(gripper, "opening"), 5.0),
                _boolean(f"{obj}_grasped", _signal(obj, "held")),
                _boolean("left_finger_contact", _signal(obj, "left_contact")),
                _boolean("right_finger_contact", _signal(obj, "right_contact")),
            ])
        else:
            rows.extend([
                _boolean(f"{obj}_grasped", _signal(obj, "held")),
                _scalar(f"{target}_joint", _signal(target, "joint"), _joint_floor(task, target)),
            ])
        return "placed", rows

    released = next(((name, args) for name, args in goals
                     if name in {"released_payload", "released_tool"}), None)
    if released is not None:
        name, args = released
        obj, target, support = args[0], args[1], args[2]
        rows = [_pose(f"{obj}_in_{target}", obj, target)]
        if name == "released_payload":
            rows.extend([
                _scalar(f"{target}_joint", _signal(target, "joint"), _joint_floor(task, target)),
                _scalar("gripper_open", _signal(gripper, "opening"), 5.0, milestone=False),
                _boolean(f"{obj}_grasped", _signal(obj, "held")),
                _boolean("left_finger_contact", _signal(obj, "left_contact"), milestone=False),
                _boolean("right_finger_contact", _signal(obj, "right_contact"), milestone=False),
                _boolean(f"{obj}_supported", _signal(obj, "supported", support)),
            ])
        else:
            rows.extend([
                _boolean(f"{obj}_supported", _signal(obj, "supported", support)),
                _boolean(f"{obj}_grasped", _signal(obj, "held")),
            ])
        rows.append(_distance(f"{obj}_{gripper}_distance", obj, gripper))
        if name == "released_tool":
            rows.append(_scalar("gripper_open", _signal(gripper, "opening"), 5.0,
                                milestone=False))
        return "released", rows

    closed = next(((name, args) for name, args in goals
                   if name in {"closed_with_payload", "closed_with_tool"}), None)
    if closed is not None:
        name, args = closed
        container, obj, support = args
        joint = _scalar(
            f"{container}_joint", _signal(container, "joint"), _joint_floor(task, container),
            saturate=(_entity_goal(task, container, "closed")
                      if name == "closed_with_tool" else None),
        )
        payload = _pose(f"{obj}_in_{container}", obj, container)
        supported = _boolean(f"{obj}_supported", _signal(obj, "supported", support))
        if name == "closed_with_payload":
            return "final", [payload, joint, supported]
        return "articulated_final", [
            _pose(f"{gripper}_in_{container}", gripper, container, milestone=False),
            _scalar("gripper_open", _signal(gripper, "opening"), 5.0, milestone=False),
            joint, payload, supported,
        ]

    # Multi-relation placement, containment, serving, and control compositions.
    switched = next(((name, args) for name, args in goals
                     if name in {"switched_on", "switched_off"}), None)
    if switched is not None and (switched[0] == "switched_off" or names == {"switched_on"}):
        name, args = switched
        control = args[0]
        state = _boolean(f"{control}_active", _signal(control, "active"))
        rows = [
            _pose(f"{gripper}_in_{control}", gripper, control, milestone=False),
            _scalar(f"{control}_joint", _signal(control, "joint"), _joint_floor(task, control)),
            state,
        ]
        for relation, relation_args in goals:
            if relation == "served_at":
                rows.append(_pose(f"{relation_args[0]}_in_{relation_args[1]}", *relation_args))
            elif relation == "contained_in":
                rows.extend([
                    _pose(f"{relation_args[0]}_in_{relation_args[1]}", *relation_args),
                    _boolean(f"{relation_args[0]}_contained",
                             _signal(relation_args[0], "contained", relation_args[1])),
                ])
        return ("articulated_final" if name == "switched_off" else "articulated"), rows

    supported = next((args for name, args in goals if name == "supported_on"), None)
    if supported is not None:
        obj, target = supported
        # A pure support goal (Coffee mug placement) uses support as the semantic milestone.
        if names == {"supported_on"}:
            return "placed", [
                _pose(f"{obj}_in_{target}", obj, target, milestone=False),
                _pose(f"{obj}_in_{gripper}", obj, gripper, milestone=False),
                _boolean(f"{obj}_supported", _signal(obj, "supported", target)),
                _boolean(f"{obj}_grasped", _signal(obj, "held"), milestone=False),
            ]
        rows = [
            _pose(f"{obj}_in_{target}", obj, target),
            _pose(f"{obj}_in_{gripper}", obj, gripper, milestone=False),
            _boolean(f"{obj}_supported", _signal(obj, "supported", target)),
            _boolean(f"{obj}_grasped", _signal(obj, "held")),
        ]
        for relation, args in goals:
            if relation == "switched_on":
                rows.append(_boolean(f"{args[0]}_active", _signal(args[0], "active")))
        return "placed", rows

    contained = next((args for name, args in goals if name == "contained_in"), None)
    closed_simple = next((args for name, args in goals if name == "closed"), None)
    if contained is not None and closed_simple is not None:
        obj, holder = contained
        lid = closed_simple[0]
        rows = [
            _pose(f"{obj}_in_{holder}", obj, holder, components=["position"]),
            _pose(f"{obj}_in_{gripper}", obj, gripper, milestone=False),
            _boolean(f"{obj}_contained", _signal(obj, "contained", holder)),
            _boolean(f"{obj}_grasped", _signal(obj, "held"), milestone=False),
            _scalar(f"{lid}_joint", _signal(lid, "joint"), _joint_floor(task, lid),
                    saturate=_entity_goal(task, lid, "closed")),
            _boolean(f"{lid}_closed", _signal(lid, "closed")),
        ]
        for relation, args in maintains:
            if relation == "supported_on":
                rows.append(_boolean(f"{args[0]}_supported",
                                     _signal(args[0], "supported", args[1])))
        return "placed_final", rows

    if contained is not None:
        obj, target = contained
        support = next((args for name, args in goals if name == "cooked_on"), None)
        if support is not None:
            support_obj, support_target, control = support
            return "released", [
                _pose(f"{obj}_in_{target}", obj, target, components=["position"]),
                _pose(f"{obj}_in_{target}", obj, target, components=["rotation"],
                      milestone=False),
                _pose(f"{obj}_in_{gripper}", obj, gripper, milestone=False),
                _pose(f"{support_obj}_in_{support_target}", support_obj, support_target,
                      milestone=False),
                _boolean(f"{obj}_contained", _signal(obj, "contained", target)),
                _boolean(f"{obj}_grasped", _signal(obj, "held"), milestone=False),
                _boolean(f"{support_obj}_supported",
                         _signal(support_obj, "supported", support_target), milestone=False),
                _boolean(f"{control}_active", _signal(control, "active"), milestone=False),
            ]

    served = next((args for name, args in goals if name == "served_at"), None)
    if served is not None:
        obj, target = served
        contents = next(args for name, args in goals if name == "contained_in")
        payload, container = contents
        return "placed", [
            _pose(f"{obj}_in_{target}", obj, target),
            _pose(f"{payload}_in_{container}", payload, container),
            _pose(f"{obj}_in_{gripper}", obj, gripper, milestone=False),
            _boolean(f"{obj}_grasped", _signal(obj, "held"), milestone=False),
            _boolean("left_finger_contact", _signal(obj, "left_contact"), milestone=False),
            _boolean("right_finger_contact", _signal(obj, "right_contact"), milestone=False),
            _boolean(f"{payload}_contained", _signal(payload, "contained", container)),
        ]

    raise ValueError(
        f"unsupported semantic goal combination for stage {task['stages'][index]['id']!r}: "
        f"{sorted(names)}"
    )


def compile_semantic_ood(task: Mapping[str, Any]) -> dict[str, Any]:
    """The compared-features contract (stage-knn-ood/1) of a task spec with semantic goals."""

    validate_semantic_task(task)
    stages = task.get("stages", [])
    parsed = [[_call(value) for value in row.get("semantic_goal", {}).get("establishes", [])]
              for row in stages]
    compiled: dict[str, Any] = {
        "schema_version": "stage-knn-ood/1",
        "precise_milestone_kinds": ["held"],
        "stages": {}, "recovery": [], "relation_lifecycles": [],
    }
    for index, row in enumerate(stages):
        kind, features = _stage_features(task, index, parsed)
        compiled["stages"][str(row["id"])] = {"kind": kind, "features": features}
        validates = row.get("semantic_goal", {}).get("validates", [])
        if validates:
            compiled["recovery"].append({
                "validated_by": str(row["id"]),
                "clears": [str(value) for value in validates],
            })

        for monitor in row.get("semantic_goal", {}).get("monitors", []):
            relation, args = _call(str(monitor["relation"]))
            until = monitor.get("until")
            if relation == "held" and until:
                until_relation, until_args = _call(str(until))
                if until_relation not in {"contained_in", "supported_on"}:
                    raise ValueError(f"unsupported held monitor terminator {until_relation!r}")
                compiled["relation_lifecycles"].append({
                    "id": str(monitor.get("id", f"{args[0]}_held_until_target")),
                    "owner_stage": str(row["id"]),
                    "violation": {"relation": "distance", "subject": args[0],
                                  "target": args[1], "greater_than": 0.08},
                    "until": {"relation": "boolean",
                              "source": _signal(until_args[0],
                                                "contained" if until_relation == "contained_in"
                                                else "supported", until_args[1]),
                              "equals": True},
                    "sustain_frames": 5,
                    "signal": "held_relation_lost_before_target",
                })
            elif relation in {"contained_in", "supported_on"} and not until:
                compiled["relation_lifecycles"].append({
                    "id": str(monitor.get("id", f"{args[0]}_{relation}_persistent")),
                    "owner_stage": str(row["id"]),
                    "violation": {"relation": "boolean",
                                  "source": _signal(args[0],
                                                    "contained" if relation == "contained_in"
                                                    else "supported", args[1]),
                                  "equals": False},
                    "sustain_frames": 5,
                    "signal": "persistent_relation_lost",
                })
            else:
                raise ValueError(f"unsupported semantic monitor {monitor!r}")
    return compiled
