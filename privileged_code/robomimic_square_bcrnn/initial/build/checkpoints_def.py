"""Postcondition checkpoints (validate=True) for the square-nut graph.

Each function is self-contained because the sidecar is generated from its
source. World bodies are in the connector (robot-base) frame, where peg1's
axis is at (0.79, 0.10) and its top at z = 0.038.
"""


def target_held(world) -> bool:
    nut = None
    for name in world.body_names():
        if "SquareNut" in name:
            nut = world.body(name)
            break
    if nut is None:
        return False
    # Both jaws on the nut. (The robot view's gripper fraction is the commanded
    # value on this connector, 0.0 right after a close, so it is not used.)
    touching = [str(c) for c in (nut.contacts or ())]
    left = any("leftfinger" in c or "finger_joint1" in c for c in touching)
    right = any("rightfinger" in c or "finger_joint2" in c for c in touching)
    return left and right


def held_diag(world) -> dict:
    out = {}
    for name in world.body_names():
        if "SquareNut" in name:
            nut = world.body(name)
            out = {"nut": name, "pos": [round(float(v), 4) for v in nut.position],
                   "contacts": sorted(str(c) for c in (nut.contacts or ()))[:8]}
            break
    out["gripper_open_fraction"] = float(world.robot().gripper_open_fraction)
    for name in ("gripper0_right_finger_joint1_tip", "gripper0_right_finger_joint2_tip",
                 "gripper0_right_eef"):
        if world.has_body(name):
            out[name] = [round(float(v), 4) for v in world.body(name).position]
    out["ee_position"] = [round(float(v), 4) for v in world.robot().ee_position]
    return out


def nut_over_peg(world) -> bool:
    nut = None
    for name in world.body_names():
        if "SquareNut" in name:
            nut = world.body(name)
            break
    if nut is None:
        return False
    x, y, z = (float(v) for v in nut.position)
    return ((x - 0.79) ** 2 + (y - 0.10) ** 2) ** 0.5 < 0.004 and z > 0.038


def nut_around_peg(world) -> bool:
    nut = None
    for name in world.body_names():
        if "SquareNut" in name:
            nut = world.body(name)
            break
    if nut is None:
        return False
    x, y, z = (float(v) for v in nut.position)
    return ((x - 0.79) ** 2 + (y - 0.10) ** 2) ** 0.5 < 0.012 and z < 0.038 - 0.03


def native_success(world) -> bool:
    nut = None
    for name in world.body_names():
        if "SquareNut" in name:
            nut = world.body(name)
            break
    if nut is None:
        return False
    x, y, z = (float(v) for v in nut.position)
    # world z < 0.870  <=>  base-frame z < 0.870 - 0.912
    return abs(x - 0.79) < 0.03 and abs(y - 0.10) < 0.03 and z < 0.870 - 0.912


def nut_peg_diag(world) -> dict:
    out = {}
    for name in world.body_names():
        if "SquareNut" in name:
            nut = world.body(name)
            x, y, z = (float(v) for v in nut.position)
            out = {"nut": name, "pos": [round(x, 4), round(y, 4), round(z, 4)],
                   "dx": round(x - 0.79, 4), "dy": round(y - 0.10, 4),
                   "quat_wxyz": [round(float(v), 4) for v in nut.quaternion_wxyz]}
            break
    out["bodies"] = [n for n in world.body_names() if "peg" in n or "Nut" in n][:6]
    out["gripper_open_fraction"] = float(world.robot().gripper_open_fraction)
    return out
