"""Plan the two-handed pinch of the pot's wire handles and the carry to the cooktop.

Each handle is a semicircular wire arch (legs about +-4 cm either side of the handle axis at the wall, the bight
about 5 cm out) rising outward from the rim at about 30 deg. Each hand approaches in the arch's own plane, fingers
roughly tangential to the pot, jaws closing along the arch-plane normal, so the near leg of the arch is squeezed
square between the pads `leg_behind_tip` behind the fingertips. Approach variants are tried until every pose of
the sequence (stand-offs, grasp, lift, carry, place, retreat) has an IK solution for that arm."""
import logging
import os
import sys
from typing import TypedDict

import numpy as np
from gap import NodeContext

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import potlib as pl  # noqa: E402

log = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    left: dict
    right: dict
    evidence: str


def run(ctx: NodeContext, pot_center: list, pot_radius: float, handle_axis_deg: float, rim_z: float,
        cooktop_center: list, cooktop_top_z: float,
        bend_radial: float = 0.008, bend_radius: float = 0.043, arch_tilt_deg: float = 30.0,
        wire_dz_at_150: float = -0.0015, leg_behind_tip: float = 0.05,
        approach_variants: list = ((0.10, 0.07), (0.08, 0.04), (0.07, 0.10), (0.06, 0.02)),
        lift: float = 0.10, lift_min: float = 0.075, place_clear: float = 0.012, carry_dz: float = 0.04,
        place_offsets: list = ((0.0, 0.04), (0.0, 0.0), (0.03, 0.04), (-0.03, 0.04), (0.0, 0.07), (0.04, 0.0),
                               (-0.04, 0.0), (0.03, 0.07), (-0.03, 0.07), (0.06, 0.03), (-0.06, 0.03), (-0.08, 0.0),
                               (-0.08, 0.05), (-0.06, -0.03), (-0.1, 0.02)),
        retreats: list = (0.10, 0.07, 0.05),
        thetas: list = (20.0, 160.0, 40.0, 140.0, 60.0, 120.0, 90.0, 75.0, 105.0), max_candidates: int = 4) -> Output:
    """The handle seen from above is a U: straight legs out of the wall, then a half circle of radius
    bend_radius whose centre is bend_radial outside the wall. A crossing angle theta picks the point on that
    half circle (0 / 180 deg = where the legs start to bend, 90 = the outermost point); the fingers cross the
    wire there along the arch's inward normal, tilted into the arch plane, the wire leg_behind_tip behind the
    fingertips. Grasp-side poses are checked per arm first; the shared pot placement (offset from the cooktop
    centre) is then chosen so both arms can carry, place and retreat."""
    c = np.array([pot_center[0], pot_center[1], 0.0])
    tilt = np.radians(arch_tilt_deg)
    rc = pot_radius + bend_radial
    cands, why = {}, {}
    for name, arm, h in (("left", 0, handle_axis_deg), ("right", 1, handle_axis_deg + 180.0)):
        a = np.radians(h)
        u = np.array([np.cos(a), np.sin(a), 0.0]); t = np.array([-np.sin(a), np.cos(a), 0.0]); z = np.array([0, 0, 1.0])
        w = np.cos(tilt) * u + np.sin(tilt) * z          # in the arch plane, outward and up
        n = np.cos(tilt) * z - np.sin(tilt) * u          # arch-plane normal (jaw closing axis)
        cands[name], why[name] = [], []
        for th in thetas:
            tr = np.radians(th)
            r = rc + bend_radius * np.sin(tr)
            A = c + r * u + bend_radius * np.cos(tr) * t
            A[2] = rim_z + wire_dz_at_150 + (r - (pot_radius + 0.023)) * np.tan(tilt)
            d = -(np.cos(tr) * t + np.sin(tr) * w)
            d /= np.linalg.norm(d)
            Rm = pl.frame(d, n)
            if Rm[:, 1] @ u < -1e-6:      # wrist body (camera mount, tool +y) must stay off the pot side
                Rm = pl.frame(d, -n)
            g = A + leg_behind_tip * d
            if not pl.ik_ok(ctx, pl.pose(g, Rm), arm):
                why[name].append(f"{th:.0f}:grasp")
                continue
            lf = next((x for x in (lift, lift_min) if pl.ik_ok(ctx, pl.pose(g + [0, 0, x], Rm), arm)), None)
            if lf is None:
                why[name].append(f"{th:.0f}:lift")
                continue
            for back, up in approach_variants:
                pre, pre_high = g - back * d, g - back * d + [0, 0, up]
                if pl.ik_ok(ctx, pl.pose(pre, Rm), arm) and pl.ik_ok(ctx, pl.pose(pre_high, Rm), arm):
                    cands[name].append({"theta": float(th), "arm": arm, "g": g, "R": Rm, "d": d, "lift": lf,
                                        "pre": pre, "pre_high": pre_high})
                    break
            else:
                why[name].append(f"{th:.0f}:approach")
            if len(cands[name]) >= max_candidates:
                break
        if not cands[name]:
            raise RuntimeError(f"{name} handle (axis {h:.1f} deg): no reachable crossing; {why[name]}")
    target0 = np.array(cooktop_center, float)
    dz = (cooktop_top_z - pl.TABLE_Z) + place_clear
    cache = {}

    def carry_ok(cd, shift, lift):
        for ret in retreats:
            key = (id(cd), tuple(np.round(shift, 4)), ret, round(lift, 4))
            if key not in cache:
                g = cd["g"]
                cache[key] = all(pl.ik_ok(ctx, pl.pose(p, cd["R"]), cd["arm"]) for p in (
                    g + shift + [0, 0, carry_dz], g + shift, g + shift - ret * cd["d"]))
            if cache[key]:
                return ret
        return None

    for off in place_offsets:
        target = target0 + np.asarray(off, float)
        shift = np.array([target[0] - c[0], target[1] - c[1], dz])
        for cl in cands["left"]:
            rl = carry_ok(cl, shift, min(cl["lift"], 1.0))
            if rl is None:
                continue
            for cr in cands["right"]:
                lift = min(cl["lift"], cr["lift"])
                rl = carry_ok(cl, shift, lift)
                if rl is None:
                    continue
                rr = carry_ok(cr, shift, lift)
                if rr is None:
                    continue
                out = {}
                for name, cd, ret in (("left", cl, rl), ("right", cr, rr)):
                    g, Rm, d = cd["g"], cd["R"], cd["d"]
                    seq = {"pre_high": cd["pre_high"], "pre": cd["pre"], "grasp": g, "lift": g + [0, 0, lift],
                           "carry": g + shift + [0, 0, carry_dz], "place": g + shift, "retreat": g + shift - ret * d}
                    out[name] = {"theta": cd["theta"], "poses": {k: pl.pose(p, Rm) for k, p in seq.items()},
                                 "grasp_point": g.tolist(), "finger_dir": d.tolist(), "jaw_axis": Rm[:, 0].tolist()}
                e = (f"lift {lift:.3f}; left theta {cl['theta']:.0f}, right theta {cr['theta']:.0f}; place offset {list(off)}; "
                     f"retreat {rl:.2f}/{rr:.2f}; shift {shift.round(3).tolist()}; "
                     f"grasp L {np.round(cl['g'], 3).tolist()} R {np.round(cr['g'], 3).tolist()}")
                log.info("plan", extra={"data": {"evidence": e}})
                return {"route": "planned", "left": out["left"], "right": out["right"], "evidence": e}
    raise RuntimeError(f"no shared placement lets both arms carry/place/retreat; left thetas "
                       f"{[x['theta'] for x in cands['left']]}, right thetas {[x['theta'] for x in cands['right']]}")
