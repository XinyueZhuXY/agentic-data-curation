"""Postcondition: the door stands open wide enough to clear the carry path."""

from gap.runtime.verify import Checkpoint


def _diag(world, outputs=None):
    out = {"door": round(float(world.articulation("microwave_1_microjoint").position), 4)}
    if outputs and "door_angle" in outputs:
        out["door_est"] = outputs["door_angle"]
    return out


def _wide(world, outputs=None):
    return float(world.articulation("microwave_1_microjoint").position) < -1.75


CHECKPOINTS = [
    Checkpoint(name="door_wide_open", subgraph="widen_door", predicate=_wide,
               rationale="door opened past 100 degrees so the hand and wrist clear it", validate=True,
               diagnostics_fn=_diag)
]
