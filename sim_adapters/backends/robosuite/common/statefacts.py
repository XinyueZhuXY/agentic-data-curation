"""Facts about a task that are measured, not asserted, using only the adapter boundary.

Nothing here knows about MuJoCo, robosuite or any particular benchmark. Everything
is derived by resetting the environment and walking the read-only state mapping,
so a new simulator gets the same briefing for free.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


DEFAULT_SCOPES = ("bodies", "sites", "joints", "observations", "task_flags", "eef_pose")
MAX_VECTOR = 32


def _is_pose(value: np.ndarray) -> bool:
    return value.shape == (4, 4) and bool(np.allclose(value[3], (0.0, 0.0, 0.0, 1.0)))


def _rotvec(rotation: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    return Rotation.from_matrix(rotation).as_rotvec()


def _is_unit_quat(value: np.ndarray) -> bool:
    return value.shape == (4,) and abs(float(np.linalg.norm(value)) - 1.0) < 1e-3


def flatten_state(state: Mapping[str, Any], scopes: Iterable[str] | None = None) -> dict[str, np.ndarray]:
    """Flatten a nested read-only state into named numeric vectors.

    4x4 homogeneous poses are split into `.pos` and `.rotvec` so that a range
    over them reads as metres and radians instead of sixteen matrix entries.
    A 7-vector whose last four components are a unit quaternion is a free joint,
    and is split the same way: a component-wise range over position and rotation
    mixed together means nothing. Images and other large arrays are skipped.
    """
    allowed = set(scopes) if scopes is not None else None
    out: dict[str, np.ndarray] = {}

    def walk(node: Any, path: str) -> None:
        if isinstance(node, Mapping):
            for key in node:
                walk(node[key], f"{path}.{key}" if path else str(key))
            return
        if isinstance(node, (bool, int, float, np.integer, np.floating, np.bool_)):
            out[path] = np.array([float(node)])
            return
        if isinstance(node, np.ndarray):
            value = np.asarray(node, dtype=np.float64)
            if _is_pose(value):
                out[f"{path}.pos"] = value[:3, 3].copy()
                out[f"{path}.rotvec"] = _rotvec(value[:3, :3])
            elif value.shape == (7,) and _is_unit_quat(value[3:]):
                out[f"{path}.pos"] = value[:3].copy()
                out[f"{path}.quat"] = value[3:].copy()
            elif value.ndim <= 1 and value.size <= MAX_VECTOR:
                out[path] = value.reshape(-1).copy()
            return
        # Strings, tuples of names (contacts) and anything else are not numeric.

    for key in state:
        if allowed is not None and key not in allowed:
            continue
        walk(state[key], str(key))
    return out


def _geodesic_span(rotvecs: np.ndarray) -> float:
    """Largest rotation angle between any two samples.

    Component-wise ranges over rotation vectors are meaningless near a half turn,
    where a motionless frame flips between +pi and -pi and reports a span of 2*pi.
    The angle between the rotations themselves has no such seam.
    """
    from scipy.spatial.transform import Rotation

    matrices = Rotation.from_rotvec(rotvecs).as_matrix()
    traces = np.einsum("iab,jab->ij", matrices, matrices)
    return float(np.arccos(np.clip((traces - 1.0) / 2.0, -1.0, 1.0)).max())


def _quat_span(quats: np.ndarray) -> float:
    """Largest rotation angle between any two unit quaternions.

    Component-wise min/max over a quaternion is close to meaningless: q and -q are
    the same rotation, so a motionless frame can report a full swing on every
    component. The angle 2*acos(|q1 . q2|) is free of both that sign ambiguity and
    of the wxyz/xyzw convention, so it is the only honest summary.
    """
    unit = quats / np.maximum(np.linalg.norm(quats, axis=1, keepdims=True), 1e-12)
    return float(2.0 * np.arccos(np.clip(np.abs(unit @ unit.T), -1.0, 1.0)).max())


#: How a flattened key should be read. Spans in different units are not comparable,
#: so the briefing ranks within a kind and never across kinds.
KIND_ORDER = ("position", "orientation", "joint", "other")
#: Preferred source when several keys carry the identical quantity.
SCOPE_RANK = {"bodies": 0, "sites": 1, "eef_pose": 1, "joints": 2, "task_flags": 3, "observations": 4}


def _kind(key: str, is_quat: bool) -> str:
    if is_quat or key.endswith(".rotvec"):
        return "orientation"
    if key.endswith(".pos") or key.startswith("sites."):
        return "position"
    if key.startswith("joints."):
        return "joint"
    return "other"


def reset_env(adapter: Any, env: Any, seed: int) -> Any:
    """Reset exactly the way -m sim_adapters.rollout does, so seeds line up with evaluation."""
    return adapter.reset(env, seed)


def _anchored_positions(
    samples: Mapping[str, list[np.ndarray]], positions: Iterable[str], anchors: Mapping[str, Any],
) -> dict[str, Any]:
    """Re-express every randomized position as a range around each declared anchor.

    World coordinates are a convention, and a range printed in them can hide the axis
    a task is actually hard along: an object sampled over 14 cm of world x and 14 cm of
    world y may vary by 6 cm in distance from the thing that has to reach it, which is
    the only one of the three numbers that constrains a policy.

    Which origins are worth this, and whether they are cylindrical, is the adapter's
    call (`RobosuiteBackend.anchor_frames`). Nothing here knows what a robot is.
    """
    out: dict[str, Any] = {}
    for label, frame in anchors.items():
        origin_key = f"bodies.{frame.get('body')}.pos"
        origins = samples.get(origin_key)
        if origins is None:
            continue  # the adapter named a body this state mapping does not report
        origin = np.vstack(origins)
        cylindrical = frame.get("coordinates", "cylindrical") == "cylindrical"
        quantities: dict[str, Any] = {}
        for key in positions:
            if key == origin_key:
                continue
            offset = np.vstack(samples[key])
            if offset.shape[1] != 3:
                continue
            offset = offset - origin
            if cylindrical:
                components = {
                    "radius_m": np.hypot(offset[:, 0], offset[:, 1]),
                    "azimuth_rad": np.arctan2(offset[:, 1], offset[:, 0]),
                    "height_m": offset[:, 2],
                }
            else:
                components = dict(zip(("dx_m", "dy_m", "dz_m"), offset.T))
            quantities[key] = {
                name: [round(float(column.min()), 4), round(float(column.max()), 4)]
                for name, column in components.items()
            }
        if not quantities:
            continue
        out[label] = {
            "body": frame.get("body"),
            "coordinates": "cylindrical" if cylindrical else "cartesian",
            "origin_world": np.round(origin.mean(axis=0), 4).tolist(),
            "origin_moves": bool(np.ptp(origin, axis=0).max() > 1e-6),
            "note": frame.get("note", ""),
            "quantities": quantities,
        }
    return out


def reset_distribution(
    adapter: Any, env: Any, seeds: Iterable[int], *, scopes: Iterable[str] | None = DEFAULT_SCOPES,
    tolerance: float = 1e-6, anchors: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Empirical range of every state quantity that the reset distribution varies.

    Geoms are excluded by default because each one is rigidly attached to a body
    that is already reported, which would otherwise bury the answer in noise.
    """
    seeds = list(seeds)
    samples: dict[str, list[np.ndarray]] = {}
    for seed in seeds:
        observation = reset_env(adapter, env, seed)
        flat = flatten_state(adapter.state(env, observation, 0), scopes)
        for key, value in flat.items():
            samples.setdefault(key, []).append(value)
    varying: dict[str, dict[str, Any]] = {}
    constant: dict[str, Any] = {}
    for key, values in samples.items():
        if len(values) != len(seeds):
            continue
        stacked = np.vstack(values)
        low, high = stacked.min(axis=0), stacked.max(axis=0)
        is_quat = key.endswith(".quat") or (
            stacked.shape[1] == 4 and bool(np.all(np.abs(np.linalg.norm(stacked, axis=1) - 1.0) < 1e-3))
        )
        entry: dict[str, Any] = {"min": low.tolist(), "max": high.tolist(), "span": (high - low).tolist()}
        if key.endswith(".rotvec"):
            entry["variation"] = entry["geodesic_span_rad"] = _geodesic_span(stacked)
        elif is_quat:
            entry["variation"] = entry["geodesic_span_rad"] = _quat_span(stacked)
        else:
            entry["variation"] = float(np.max(high - low))
        entry["kind"] = _kind(key, is_quat)
        if entry["variation"] > tolerance:
            varying[key] = entry
        else:
            constant[key] = {"value": low.tolist()}

    # The same physical quantity usually reaches the state mapping by several
    # routes (a body pose, its site, and a derived observation). Report it once,
    # under the most direct name, and say what the other names for it are.
    by_signature: dict[tuple, list[str]] = {}
    for key, entry in varying.items():
        # Deliberately not keyed on kind: an observation named `..._pos` and the body
        # pose it is derived from must fold together, and the surviving name is the
        # most direct one, which is also the one whose kind is known.
        signature = (tuple(np.round(entry["min"], 6)), tuple(np.round(entry["max"], 6)))
        by_signature.setdefault(signature, []).append(key)
    duplicates = 0
    ordered: list[tuple[int, float, str, dict[str, Any]]] = []
    for keys in by_signature.values():
        keys.sort(key=lambda name: (SCOPE_RANK.get(name.split(".", 1)[0], 9), name))
        head, entry = keys[0], varying[keys[0]]
        if len(keys) > 1:
            entry["same_value_as"] = keys[1:]
            duplicates += len(keys) - 1
        ordered.append((KIND_ORDER.index(entry["kind"]), -entry["variation"], head, entry))
    ordered.sort(key=lambda item: (item[0], item[1], item[2]))

    return {
        "num_seeds": len(seeds),
        "seeds": [seeds[0], seeds[-1]] if seeds else [],
        "scopes": list(scopes) if scopes is not None else "all",
        "note": (
            "Ranges are the observed min/max over the sampled seeds, so they are a lower "
            "bound on the true reset distribution. Rows are grouped by kind and ranked "
            "within a group, because a span in newtons and a span in metres are not "
            "comparable numbers. For anything rotational read `geodesic_span_rad`, the "
            "largest angle between two sampled orientations: component-wise ranges over "
            "rotation vectors and quaternions are corrupted by the pi seam and by the q/-q "
            "sign ambiguity. `same_value_as` lists other state names carrying the identical "
            "quantity."
        ),
        "duplicate_names_folded": duplicates,
        "randomized": {key: entry for _, _, key, entry in ordered},
        "anchored": _anchored_positions(
            samples,
            [key for _, _, key, entry in ordered if entry["kind"] == "position"],
            anchors or {},
        ),
        "fixed": dict(sorted(constant.items())),
    }


def merge_kinematics(samples: Sequence[Mapping[str, Any]], seeds: Sequence[int]) -> dict[str, Any]:
    """Fold per-reset geometry samples into one table that admits what varies.

    Model geometry is usually static, but some benchmarks resample object
    dimensions every episode. Reporting a single sample as if it were a constant
    invites a policy to hard-code a number that is only right once, so anything
    that moves between resets is reported as a range and flagged.
    """
    if not any(samples):  # an adapter that does not implement the hook stays silent
        return {}
    merged = deepcopy(dict(samples[0]))
    bodies = merged.get("bodies") or {}
    for name, entry in bodies.items():
        try:
            peers = [sample["bodies"][name] for sample in samples]
            blocks = [np.array([peer["geoms"][index][key] for peer in peers], dtype=np.float64)
                      for index in range(len(entry["geoms"])) for key in ("half_extent", "pos")]
        except (KeyError, IndexError):
            continue  # the model is not comparable across resets; keep the first sample
        for index, geom in enumerate(entry["geoms"]):
            for offset, key in enumerate(("half_extent", "pos")):
                block = blocks[2 * index + offset]
                if float((block.max(axis=0) - block.min(axis=0)).max()) > 1e-9:
                    geom[key] = block.mean(axis=0).round(5).tolist()
                    geom[f"{key}_range"] = [block.min(axis=0).round(5).tolist(),
                                            block.max(axis=0).round(5).tolist()]
                    geom["varies_across_resets"] = True
        lows = np.array([peer["local_aabb"][0] for peer in peers], dtype=np.float64)
        highs = np.array([peer["local_aabb"][1] for peer in peers], dtype=np.float64)
        entry["local_aabb"] = [lows.min(axis=0).round(5).tolist(), highs.max(axis=0).round(5).tolist()]
        entry["varies_across_resets"] = any(geom.get("varies_across_resets") for geom in entry["geoms"])
    merged["sampled_seeds"] = list(seeds)
    merged["local_aabb"] = (merged.get("local_aabb", "")
                            or "[min, max] corner of the body's collision geoms, in the body frame")
    merged["varying_bodies"] = sorted(name for name, entry in bodies.items()
                                      if entry.get("varies_across_resets"))
    if merged["varying_bodies"]:
        merged["varies_note"] = (
            "These bodies are resampled every episode: " + ", ".join(merged["varying_bodies"])
            + ". Their sizes below are means with a `_range`, and each body's bounds are the "
            "union over samples. Do not hard-code a single dimension for them; read the pose "
            "from state and leave clearance for the whole range."
        )
    return merged


def _probe_action(shape: tuple[int, ...], step: int) -> np.ndarray:
    """A deterministic, contact-making action sequence used only to test repeatability."""
    index = np.arange(int(np.prod(shape)), dtype=np.float64)
    value = 0.6 * np.sin(0.11 * step * (1.0 + 0.37 * index) + 0.5 * index)
    return np.clip(value, -1.0, 1.0).reshape(shape)


def determinism_check(adapter: Any, env: Any, seeds: Iterable[int], steps: int = 60) -> dict[str, Any]:
    """Replay one fixed action sequence twice per seed and diff the resulting states.

    Whether the evaluation is repeatable decides the entire development loop: if it
    is, every measured difference between two policies is causal, one run per
    candidate is enough, and screening on a small fixed seed set is sound.
    """
    shape = tuple(adapter.action_spec()["shape"])
    runs = []
    for _ in range(2):
        digests = {}
        for seed in seeds:
            observation = reset_env(adapter, env, seed)
            for step in range(steps):
                observation, _, _, _ = env.step(_probe_action(shape, step))
            flat = flatten_state(adapter.state(env, observation, steps), DEFAULT_SCOPES)
            digests[seed] = np.concatenate([flat[key] for key in sorted(flat)])
        runs.append(digests)
    deltas = {
        seed: float(np.max(np.abs(runs[0][seed] - runs[1][seed]))) for seed in runs[0]
    }
    worst = max(deltas.values()) if deltas else 0.0
    return {
        "seeds": sorted(deltas),
        "steps_per_seed": steps,
        "max_state_difference": worst,
        "deterministic": bool(worst == 0.0),
        "implication": (
            "Identical bytes on identical seeds give identical results. Any change in a "
            "measured score is caused by your edit, never by sampling noise: run each "
            "candidate once, and screen on a small fixed seed set before spending a full "
            "split." if worst == 0.0 else
            "Repeated runs diverge, so a score difference may be noise. Compare candidates "
            "on the same seeds and treat small differences as unresolved."
        ),
    }
