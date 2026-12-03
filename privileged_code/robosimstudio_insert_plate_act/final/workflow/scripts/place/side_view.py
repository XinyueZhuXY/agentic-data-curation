"""Park the left wrist camera beside the rack, looking across the rails at peg-top height
(pointing-wrist-cameras recipe: mount read from one observation, look-at rotation with the image
kept upright, planner-checked, bounded joint steps).  From there the held plate's lower rim and the
pegs it must pass between are seen side by side at the same distance."""
import logging
import os
import sys
from typing import TypedDict

import numpy as np
from gap import NodeContext

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
import plib  # noqa: E402

log = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    camera_pose: dict
    evidence: str


def look_rotation(cam_pos, target, up_hint):
    z = target - cam_pos
    z = z / np.linalg.norm(z)
    up = up_hint - (up_hint @ z) * z
    y = -up / np.linalg.norm(up)
    x = np.cross(y, z)
    return np.column_stack([x, y, z])


def run(ctx: NodeContext, slot_center: dict, rail_dir: dict, rail_top_z: float, arm_id: int = 0,
        cam_name: str = "left_wrist", distances: list = (0.28, 0.31, 0.34), rises: list = (0.07, 0.10, 0.04),
        look_up: float = 0.065, step: float = 0.07,
        azimuths: list = (0, 25, -25, 45), rolls: list = (0, 90, -90, 180, 45, -45, 135, -135)) -> Output:
    sc = plib.vec(slot_center)
    d = plib.vec(rail_dir)
    d = np.array([d[0], d[1], 0.0]) / np.linalg.norm(d[:2])
    perp = np.array([-d[1], d[0], 0.0])
    if perp[1] < 0:                 # the side facing the left arm
        perp = -perp
    target = np.array([sc[0], sc[1], float(rail_top_z) + look_up])
    obs = ctx.tool("robot.get_observation")
    cam = plib.camera(obs, cam_name)
    ee0 = plib.mat(plib.arm_state(obs, arm_id)["ee_pose"])
    mount = np.linalg.inv(ee0) @ plib.cam_matrix(cam)
    notes = []
    from scipy.spatial.transform import Rotation  # noqa: PLC0415
    for dist in distances:
        for rise in rises:
            for az in azimuths:
                ca, sa = np.cos(np.radians(az)), np.sin(np.radians(az))
                dirn = ca * perp + sa * d                     # mostly across the rails
                cpos = target + dist * dirn + np.array([0.0, 0.0, rise])
                R0 = look_rotation(cpos, target, np.array([0.0, 0.0, 1.0]))
                best = None
                for roll in rolls:                            # image roll is free: only 3-D points are used
                    R = R0 @ Rotation.from_euler("z", roll, degrees=True).as_matrix()
                    T = plib.frame(R, cpos) @ np.linalg.inv(mount)
                    p = plib.plan(ctx, "joint", T, arm_id, 20)
                    ok, why = plib.plan_ok(p, 0.006, 3.0)
                    if ok:
                        best = (plib.path_len(p), p, R, roll)
                        break
                    notes.append(f"{dist:.2f}/{rise:.2f}/{az}/{roll}: {why}")
                if best is not None:
                    _, p, R, roll = best
                    plib.execute(ctx, p, arm_id, step)
                    plib.wait_still(ctx, arm_id)
                    ev = (f"left camera {dist * 1000:.0f} mm beside the slot (azimuth {az} deg, roll {roll} deg), "
                          f"{rise * 1000:.0f} mm above the look point")
                    log.info(ev)
                    return {"route": "viewing", "camera_pose": plib.pose(plib.frame(R, cpos)), "evidence": ev}
    raise RuntimeError("side view unreachable: " + "; ".join(notes[-6:])[:400])
