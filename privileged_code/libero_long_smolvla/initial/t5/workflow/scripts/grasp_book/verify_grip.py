"""Is something between the jaws? Read the hand's own finger positions after the close.

The jaws were commanded fully closed. Closed on the book they stop at its
thickness; closed on nothing they come together. The jaw width is the sum of
the two finger joint positions in the arm's proprioceptive state
(``robot.get_observation`` -> ``arms[0].proprio_state``, last two entries); a
width inside ``[min_width_m, max_width_m]`` means held. ``gripper_fraction`` in
the same arm state is the commanded opening, not a measurement, so it is not
used. No simulator contact is consulted.
"""

from typing import Any, TypedDict

from gap import NodeContext


class Output(TypedDict):
    route: str
    jaw_width_m: float
    evidence: str


def run(ctx: NodeContext, arms: list, min_width_m: float = 0.015, max_width_m: float = 0.05) -> Output:
    arm: dict[str, Any] = (arms or [{}])[0]
    q = arm.get("gripper_qpos")
    if q is None:
        q = arm.get("proprio_state")
        q = [] if q is None else list(q)[-2:]
    q = [float(v) for v in q]
    width = abs(float(q[0])) + abs(float(q[1])) if len(q) == 2 else 0.0
    held = min_width_m <= width <= max_width_m
    return {"route": "held" if held else "missed", "jaw_width_m": width,
            "evidence": f"jaw width {width * 1000:.1f} mm after close; held band "
                        f"{min_width_m * 1000:.0f}-{max_width_m * 1000:.0f} mm"}
