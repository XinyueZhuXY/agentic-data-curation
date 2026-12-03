"""locate_bell postcondition: the button seen in depth lies over the bell's true position."""

from gap.runtime.verify.checkpoints import Checkpoint


def _err(world, outputs):
    bell = world.body("bell")
    b = outputs["button"]
    return ((b["x"] - bell.x) ** 2 + (b["y"] - bell.y) ** 2) ** 0.5


def _diag(world, outputs):
    bell = world.body("bell")
    b = outputs.get("button") or {}
    return {"bell_xyz": [bell.x, bell.y, bell.z], "bell_top_z": bell.top_z, "button": b,
            "xy_error_m": _err(world, outputs) if b else None, "arm_id": outputs.get("arm_id")}


CHECKPOINTS = [
    Checkpoint(
        name="button_over_bell",
        subgraph="locate_bell",
        predicate=lambda world, outputs: _err(world, outputs) < 0.015,
        rationale="success needs the closed fingers within 2.5 cm (xy) of the button; perception must be well inside that",
        validate=True,
        diagnostics_fn=_diag,
    ),
]
