"""Where the hand must be for the held pot to stand centred on the burner.

The pot hangs from its lid knob straight under the jaws, so the release pose is
the surveyed burner centre in x/y, with the hand at the height that puts the
pot's base ``clearance`` above the burner's measured top: the grip point sat
``grip_below_top`` under the pot's top (its measured height above the table),
and the commanded pose is ``tcp_drop`` above the grip point. The wrist keeps the
rotation it carries the pot with; the carry height is the current height plus
``carry_lift``.
"""

from typing import TypedDict

from gap import NodeContext


class Output(TypedDict):
    drop_x: float
    drop_y: float
    drop_position: dict
    drop_rotation: dict
    safe_height: float


def run(ctx: NodeContext, burner_center: dict, pot_center: dict, pot_top_z: float,
        grip_below_top: float = 0.009, tcp_drop: float = 0.107, clearance: float = -0.002,
        carry_lift: float = 0.10) -> Output:
    cur = ctx.tool("robot.get_ee_pose")["pose"]
    pot_h = float(pot_top_z) - float(pot_center["z"])
    bx, by = float(burner_center["x"]), float(burner_center["y"])
    bz = float(burner_center["z"]) + clearance + pot_h - grip_below_top + tcp_drop
    safe = max(float(cur["position"]["z"]) + carry_lift, bz + 0.05)
    return {"drop_x": bx, "drop_y": by, "drop_position": {"x": bx, "y": by, "z": bz},
            "drop_rotation": dict(cur["rotation"]), "safe_height": safe}
