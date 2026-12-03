"""Command the gripper (close or open) one control step at a time until the fingers stop moving.

Replaces a fixed ``settle_steps`` hold: the next motion starts as soon as the jaw gap is
stable (a visible event in the policy's own hand state), not after a hidden timer.
``max_steps`` caps it at the original hold length.
"""
from typing import TypedDict
from gap import NodeContext


class Output(TypedDict):
    grip_width_m: float
    grip_steps: int


def _gap(ctx, arm_id=0):
    try:
        p = ctx.tool("robot.get_observation")["arms"][arm_id].get("proprio_state")
        return float(p[-2]) - float(p[-1])
    except Exception:  # noqa: BLE001
        return None


def run(ctx: NodeContext, close: bool = True, max_steps: int = 25, tol_m: float = 0.0004,
        extra_steps: int = 1, min_steps: int = 2) -> Output:
    tool = "robot.close_gripper" if close else "robot.open_gripper"
    prev = _gap(ctx)
    n = 0
    still = 0
    while n < int(max_steps):
        ctx.tool(tool, settle_steps=1)
        n += 1
        g = _gap(ctx)
        if g is None or prev is None:
            prev = g
            continue
        if n >= min_steps and abs(g - prev) < tol_m:
            still += 1
            if still >= extra_steps:
                break
        else:
            still = 0
        prev = g
    return {"grip_width_m": float(prev if prev is not None else -1.0), "grip_steps": n}
