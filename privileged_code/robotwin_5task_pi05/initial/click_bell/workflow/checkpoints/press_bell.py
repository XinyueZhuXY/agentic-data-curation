"""press_bell postcondition: the sweep stopped on the bell, with the gripper centre over its button."""

from gap.runtime.verify.checkpoints import Checkpoint


def _xy(world, outputs):
    bell = world.body("bell")
    tcp = outputs["verification"]["tcp"]
    return ((tcp[0] - bell.x) ** 2 + (tcp[1] - bell.y) ** 2) ** 0.5


def _diag(world, outputs):
    bell = world.body("bell")
    v = outputs.get("verification") or {}
    return {"bell_xyz": [bell.x, bell.y, bell.z], "bell_top_z": bell.top_z, "verification": v,
            "tcp_xy_to_bell_m": _xy(world, outputs) if v.get("tcp") else None}


CHECKPOINTS = [
    Checkpoint(
        name="stopped_on_button",
        subgraph="press_bell",
        predicate=lambda world, outputs: bool(outputs["verification"]["satisfied"]) and _xy(world, outputs) < 0.02,
        rationale="contact stall over the bell centre is what presses the button",
        validate=True,
        diagnostics_fn=_diag,
    ),
]
