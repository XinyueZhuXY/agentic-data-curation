"""Diagnostic only: IK reachability grid for a hand pointing along +x (and tilted variants)."""
from typing import TypedDict
import numpy as np
from scipy.spatial.transform import Rotation
from gap import NodeContext


class Output(TypedDict):
    info: dict


def run(ctx: NodeContext) -> Output:
    base = Rotation.from_quat([-0.0126, 0.729, 0.0119, 0.684])  # hand pointing +x, jaws across y
    out = {}
    for tilt in (0, 20, -20):
        R = Rotation.from_rotvec([0, np.radians(tilt), 0]) * base
        x, y, z, w = R.as_quat()
        rows = []
        for zz in (0.78, 0.82, 0.86, 0.90, 0.95, 1.0, 1.08):
            row = ""
            for xx in (0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85):
                try:
                    r = ctx.tool("robot.solve_ik", pose={"position": {"x": xx, "y": 0.04, "z": zz},
                                                          "rotation": {"w": w, "x": x, "y": y, "z": z}})
                    row += "#" if r.get("success", True) else "."
                except Exception:  # noqa: BLE001
                    row += "."
            rows.append(f"{zz:.2f} {row}")
        out[f"tilt{tilt}"] = rows
    return {"info": out}
