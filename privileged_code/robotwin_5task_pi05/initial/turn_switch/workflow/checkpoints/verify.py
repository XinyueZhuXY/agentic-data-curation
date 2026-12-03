"""Checkpoint on the verify subgraph: the switch's rocker joint ended within the task's 0.05 rad of its upper limit.

Diagnostic only (privileged ground truth checked when the subgraph exits, never a policy input)."""

from gap.runtime.verify.checkpoints import Checkpoint


def _names(world):
    names = world.articulation_names
    return list(names() if callable(names) else names)


def _rocker(world):
    names = _names(world)
    name = next((n for n in names if "switch" in n.lower()), names[0] if names else None)
    return name, world.articulation(name)


def _value(dof):
    for key in ("position", "qpos", "value", "q"):
        v = dof.get(key) if isinstance(dof, dict) else getattr(dof, key, None)
        if v is not None:
            return float(v)
    return float(dof)


def _limits(dof):
    for key in ("limits", "range"):
        v = dof.get(key) if isinstance(dof, dict) else getattr(dof, key, None)
        if v is not None:
            return float(v[0]), float(v[1])
    lo = dof.get("lower") if isinstance(dof, dict) else getattr(dof, "lower", None)
    hi = dof.get("upper") if isinstance(dof, dict) else getattr(dof, "upper", None)
    return float(lo), float(hi)


def rocker_at_upper_limit(world) -> bool:
    _, dof = _rocker(world)
    return _value(dof) >= _limits(dof)[1] - 0.05


def rocker_diagnostics(world) -> dict:
    out = {"articulations": _names(world)}
    try:
        name, dof = _rocker(world)
        out.update({"name": name, "dof": repr(dof)[:400]})
        lo, hi = _limits(dof)
        q = _value(dof)
        out.update({"q": q, "lower": lo, "upper": hi, "fraction": (q - lo) / max(hi - lo, 1e-9)})
    except Exception as e:  # noqa: BLE001
        out["error"] = repr(e)[:300]
    return out


CHECKPOINTS = [
    Checkpoint(
        name="rocker_at_upper_limit",
        subgraph="verify",
        predicate=rocker_at_upper_limit,
        rationale="After a press and a fresh look the rocker should sit at the far end of its travel "
                  "(the task's own success test).",
        validate=True,
        diagnostics_fn=rocker_diagnostics,
    ),
]
