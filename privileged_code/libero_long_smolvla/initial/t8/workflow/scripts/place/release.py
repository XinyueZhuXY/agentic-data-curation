"""Open the jaws on the plate, let the pot settle, and back straight up off it."""

from typing import TypedDict

from gap import NodeContext


class Output(TypedDict):
    done: bool


def run(ctx: NodeContext, place_position: dict[str, float], settle_steps: int = 12, up_m: float = 0.08) -> Output:
    ctx.tool("robot.open_gripper", settle_steps=int(settle_steps))
    rotation = ctx.tool("robot.get_ee_pose")["pose"]["rotation"]
    p = place_position
    ctx.tool("robot.go_to_pose_cartesian", pose={
        "position": {"x": float(p["x"]), "y": float(p["y"]), "z": float(p["z"]) + up_m}, "rotation": rotation})
    return {"done": True}
