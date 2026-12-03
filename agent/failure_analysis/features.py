"""Compile declarative task contracts into stage-kNN physical feature vectors.

This module deliberately knows no task names, stage names, simulator body names, or failure
cases.  A thin environment adapter exposes named physical tracks; the task contract declares
which relations matter to each stage and how long-lived relations should be monitored.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from .relations import compile_semantic_ood


@dataclass(frozen=True)
class PhysicalStateTracks:
    """Task-neutral, per-frame physical signals supplied by an environment adapter."""

    positions: Mapping[str, np.ndarray]
    rotations: Mapping[str, np.ndarray]
    scalars: Mapping[str, np.ndarray]
    booleans: Mapping[str, np.ndarray]

    @property
    def length(self) -> int:
        groups = (self.positions, self.rotations, self.scalars, self.booleans)
        for group in groups:
            if group:
                return len(next(iter(group.values())))
        raise ValueError("physical tracks are empty")


@dataclass(frozen=True)
class CompiledStageFeatures:
    values: np.ndarray
    names: list[str]
    scale_floors: np.ndarray
    milestone_mask: np.ndarray


def localization_contract(task: Mapping[str, Any]) -> Mapping[str, Any]:
    contract = task.get("ood_localization")
    if contract is None:
        contract = compile_semantic_ood(task)
    if not isinstance(contract, Mapping):
        raise ValueError("task has neither semantic goals nor an ood_localization contract")
    if contract.get("schema_version") != "stage-knn-ood/1":
        raise ValueError(
            f"unsupported ood_localization schema {contract.get('schema_version')!r}"
        )
    stage_ids = [str(row["id"]) for row in task.get("stages", [])]
    declared = contract.get("stages")
    if not isinstance(declared, Mapping) or list(declared) != stage_ids:
        raise ValueError("ood_localization stages must exactly match task stage order")
    return contract


def stage_kinds(task: Mapping[str, Any]) -> dict[str, str]:
    contract = localization_contract(task)
    return {str(stage): str(spec["kind"])
            for stage, spec in contract["stages"].items()}


def milestone_margins(task: Mapping[str, Any], default: float) -> dict[str, float]:
    """Derive precise handoff margins from relation kind, not task/stage names."""

    precise = set(localization_contract(task).get("precise_milestone_kinds", ["held"]))
    return {stage: 1.0 for stage, kind in stage_kinds(task).items() if kind in precise}


def recovery_resets(task: Mapping[str, Any]) -> dict[str, set[str]]:
    """Compile declarative downstream validation into the localizer's reset mapping."""

    contract = localization_contract(task)
    known = set(contract["stages"])
    result: dict[str, set[str]] = {}
    for index, row in enumerate(contract.get("recovery", [])):
        milestone = str(row.get("validated_by", ""))
        clears = {str(value) for value in row.get("clears", [])}
        unknown = ({milestone} | clears) - known
        if unknown:
            raise ValueError(f"ood_localization.recovery[{index}] has unknown stages {unknown}")
        result.setdefault(milestone, set()).update(clears)
    return result


def _track(mapping: Mapping[str, np.ndarray], name: str, length: int) -> np.ndarray:
    try:
        value = np.asarray(mapping[name], float)
    except KeyError as error:
        raise ValueError(f"physical adapter has no track {name!r}") from error
    if len(value) != length:
        raise ValueError(f"track {name!r} has {len(value)} frames, expected {length}")
    return value


def _relative_pose(tracks: PhysicalStateTracks, subject: str, target: str) -> np.ndarray:
    length = tracks.length
    subject_position = _track(tracks.positions, subject, length)
    target_position = _track(tracks.positions, target, length)
    subject_rotation = _track(tracks.rotations, subject, length)
    target_rotation = _track(tracks.rotations, target, length)
    position = np.einsum(
        "tji,tj->ti", target_rotation, subject_position - target_position
    )
    rotation = np.einsum(
        "tji,tjk->tik", target_rotation, subject_rotation
    ).reshape(length, 9)
    return np.concatenate([position, rotation], axis=1)


def _append(
    blocks: list[np.ndarray], names: list[str], floors: list[float], milestone: list[bool],
    values: np.ndarray, base_name: str, suffixes: list[str], floor: float,
    milestone_components: set[str],
) -> None:
    blocks.append(np.asarray(values, float))
    names.extend(base_name + suffix for suffix in suffixes)
    floors.extend([float(floor)] * len(suffixes))
    milestone.extend([component in milestone_components for component in suffixes])


def compile_stage_features(
    task: Mapping[str, Any], tracks: PhysicalStateTracks, stage: str,
) -> CompiledStageFeatures:
    """Compile one stage without branches on task name or stage name."""

    contract = localization_contract(task)
    try:
        specs = contract["stages"][stage]["features"]
    except KeyError as error:
        raise ValueError(f"no feature contract for stage {stage!r}") from error
    if not isinstance(specs, list) or not specs:
        raise ValueError(f"stage {stage!r} has no declared OOD features")

    length = tracks.length
    blocks: list[np.ndarray] = []
    names: list[str] = []
    floors: list[float] = []
    milestone: list[bool] = []
    entities = set(task.get("semantic_entities", {}))

    for index, spec in enumerate(specs):
        relation = str(spec.get("relation", ""))
        name = str(spec.get("name", ""))
        if not name:
            raise ValueError(f"{stage}.features[{index}] has no name")
        if relation == "relative_pose":
            subject, target = str(spec["subject"]), str(spec["target"])
            unknown = {subject, target} - entities
            if unknown:
                raise ValueError(f"{stage}.{name} names unknown entities {sorted(unknown)}")
            pose = _relative_pose(tracks, subject, target)
            components = list(spec.get("components", ["position", "rotation"]))
            milestone_components = set(spec.get(
                "milestone_components", components if spec.get("milestone", True) else []
            ))
            selected: list[tuple[np.ndarray, str, list[str], float, set[str]]] = []
            if "position" in components:
                selected.append((pose[:, :3], f"{name}.position",
                                 [".0", ".1", ".2"],
                                 float(spec.get("position_floor", 0.010)),
                                 {f".{i}" for i in range(3)}
                                 if "position" in milestone_components else set()))
            if "z" in components:
                selected.append((pose[:, 2:3], name, [".pz"],
                                 float(spec.get("position_floor", 0.010)),
                                 {".pz"} if "z" in milestone_components else set()))
            if "rotation" in components:
                selected.append((pose[:, 3:], f"{name}.rotation",
                                 [f".{i}" for i in range(9)],
                                 float(spec.get("rotation_floor", 0.050)),
                                 {f".{i}" for i in range(9)}
                                 if "rotation" in milestone_components else set()))
            unknown_components = set(components) - {"position", "z", "rotation"}
            if unknown_components:
                raise ValueError(f"unsupported relative-pose components {unknown_components}")
            for values, base, suffixes, floor, mask in selected:
                _append(blocks, names, floors, milestone, values, base, suffixes,
                        floor, mask)
            continue

        if relation in {"scalar", "boolean"}:
            source = str(spec.get("source", name))
            mapping = tracks.scalars if relation == "scalar" else tracks.booleans
            values = _track(mapping, source, length).reshape(length, -1)
            if values.shape[1] != 1:
                raise ValueError(f"{stage}.{name} must be a scalar track")
            saturate = spec.get("saturate", {})
            if "at_least" in saturate:
                values = np.minimum(values, float(saturate["at_least"]))
            if "at_most" in saturate:
                values = np.maximum(values, float(saturate["at_most"]))
            floor = float(spec.get("scale_floor", 1.0 if relation == "boolean" else 0.010))
            is_milestone = bool(spec.get("milestone", True))
            _append(blocks, names, floors, milestone, values, name, [""], floor,
                    {""} if is_milestone else set())
            continue

        if relation == "distance":
            subject, target = str(spec["subject"]), str(spec["target"])
            unknown = {subject, target} - entities
            if unknown:
                raise ValueError(f"{stage}.{name} names unknown entities {sorted(unknown)}")
            delta = (_track(tracks.positions, subject, length) -
                     _track(tracks.positions, target, length))
            values = np.linalg.norm(delta, axis=1, keepdims=True)
            is_milestone = bool(spec.get("milestone", True))
            _append(blocks, names, floors, milestone, values, name, [""],
                    float(spec.get("scale_floor", 0.010)),
                    {""} if is_milestone else set())
            continue

        raise ValueError(f"unsupported OOD relation {relation!r} in {stage}.{name}")

    if not any(milestone):
        raise ValueError(f"stage {stage!r} has no milestone features")
    return CompiledStageFeatures(
        np.concatenate(blocks, axis=1), names, np.asarray(floors, float),
        np.asarray(milestone, bool),
    )


def _condition(tracks: PhysicalStateTracks, spec: Mapping[str, Any]) -> np.ndarray:
    relation = str(spec.get("relation", ""))
    if relation == "boolean":
        values = _track(tracks.booleans, str(spec["source"]), tracks.length).astype(bool)
        return values == bool(spec.get("equals", True))
    if relation == "distance":
        subject, target = str(spec["subject"]), str(spec["target"])
        distance = np.linalg.norm(
            _track(tracks.positions, subject, tracks.length) -
            _track(tracks.positions, target, tracks.length), axis=1
        )
        if "greater_than" in spec:
            return distance > float(spec["greater_than"])
        if "less_than" in spec:
            return distance < float(spec["less_than"])
    raise ValueError(f"unsupported lifecycle condition {dict(spec)!r}")


def _first_sustained(mask: np.ndarray, start: int, frames: int) -> int | None:
    for end in range(start + frames - 1, len(mask)):
        if bool(np.all(mask[end - frames + 1:end + 1])):
            return end
    return None


def relation_lifecycle_evidence(
    task: Mapping[str, Any], tracks: PhysicalStateTracks, done_at: Mapping[str, int],
) -> list[tuple[int, int, str, str, float]]:
    """Evaluate declarative long-lived relations and assign loss to their owner stage."""

    contract = localization_contract(task)
    stages = list(contract["stages"])
    evidence = []
    for index, monitor in enumerate(contract.get("relation_lifecycles", [])):
        owner = str(monitor.get("owner_stage", ""))
        if owner not in stages:
            raise ValueError(f"relation_lifecycles[{index}] has unknown owner {owner!r}")
        if owner not in done_at:
            continue
        start = int(done_at[owner]) + int(monitor.get("start_offset_frames", 1))
        if start >= tracks.length:
            continue
        violation = _condition(tracks, monitor["violation"])
        frames = max(1, int(monitor.get("sustain_frames", 5)))
        loss = _first_sustained(violation, start, frames)
        if loss is None:
            continue
        until = monitor.get("until")
        if until is not None:
            stop_frames = np.flatnonzero(_condition(tracks, until)[start:])
            stop = start + int(stop_frames[0]) if len(stop_frames) else tracks.length
            if loss >= stop:
                continue
        evidence.append((loss, stages.index(owner), str(monitor["signal"]), owner, 1.0))
    return evidence
