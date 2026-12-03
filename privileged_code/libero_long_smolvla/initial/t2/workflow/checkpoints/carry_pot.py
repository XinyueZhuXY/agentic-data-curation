from gap.runtime.verify import Checkpoint
# shared checkpoint helpers (inlined into each workflow/checkpoints/<sg>.py)
import math
import numpy as np


def _pos(world, name):
    return np.asarray(world.body(name).position, dtype=float)


def _knob(world):
    return float(world.articulation("flat_stove_1_button").position)


def _burner_xy(world):
    # the burner plate is the stove body's +x half: 15 cm in front of the knob pivot
    return _pos(world, "flat_stove_1")[:2] + np.array([0.15, 0.0])


def gt_diag(world):
    out = {}
    try:
        pot = world.body("moka_pot_1")
        out["pot_pos"] = [round(float(v), 4) for v in pot.position]
        out["pot_quat_wxyz"] = [round(float(v), 4) for v in pot.quaternion_wxyz]
        out["pot_bottom_z"] = round(float(pot.bottom_z), 4)
        out["pot_contacts"] = sorted(pot.contacts)[:10]
        out["pan_contacts"] = sorted(world.body("chefmate_8_frypan_1").contacts)[:10]
        out["stove_contacts"] = sorted(world.body("flat_stove_1").contacts)[:10]
    except Exception as e:
        out["pot"] = f"ERR {e}"[:200]
    try:
        out["stove_pos"] = [round(float(v), 4) for v in _pos(world, "flat_stove_1")]
        out["burner_xy"] = [round(float(v), 4) for v in _burner_xy(world)]
        out["knob_rad"] = round(_knob(world), 4)
    except Exception as e:
        out["stove"] = f"ERR {e}"[:200]
    try:
        r = world.robot()
        out["grip_site"] = [round(float(v), 4) for v in r.ee_position]
        out["gripper_open"] = round(float(r.gripper_open_fraction), 3)
    except Exception as e:
        out["robot"] = f"ERR {e}"[:200]
    try:
        if "pot_pos" in out:
            d = np.asarray(out["pot_pos"][:2]) - _burner_xy(world)
            out["pot_minus_burner_xy"] = [round(float(v), 4) for v in d]
    except Exception:
        pass
    return out

CHECKPOINTS = [
    Checkpoint(name='pot_carried', subgraph='carry_pot', predicate=lambda w: w.body('moka_pot_1').is_grasped and w.body('moka_pot_1').bottom_z > 0.03, diagnostics_fn=gt_diag, rationale='the pot hangs in the jaws above the stove', validate=True),
]
