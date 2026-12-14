"""GaP connector of the RoboCasa GR-1 tabletop tasks: the DexMimicGen connector (two arms with dexterous hands) with this
benchmark's robot, entities and scene state (skills.py)."""
from __future__ import annotations

import numpy as np

from benchmarks.dexmimicgen.gap_connector import DexMimicGenConnector
from benchmarks.gap_common.geometry import pose, to_se3, vec
from benchmarks.robocasa import skills as S


class RoboCasaConnector(DexMimicGenConnector):
    POWER = "closed"

    def make_robot(self, env):
        return S.GR1Fourier(env)

    # ---- robot.*
    def robot_tools(self) -> dict:
        return {**super().robot_tools(), "robot.get_home_pose": (
            self._get_home_pose, "A hand's grip-site pose at the episode start (a safe pose to retreat to).")}

    def _get_home_pose(self, arm_id: int = 0) -> dict:
        return {"pose": to_se3(self.robot.home[int(arm_id)]), "arm_id": int(arm_id)}

    def _describe_hand(self, arm_id: int = 0) -> dict:
        return {**super()._describe_hand(arm_id), "max_rad": vec(self.robot.JOINT_MAX),
                "current_command": vec(self.robot.hands[int(arm_id)]), "current_joints": vec(self.robot.joints(int(arm_id)))}

    # ---- sim.*
    def sim_tools(self) -> dict:
        return {**super().sim_tools(), "sim.get_microwave": (
            self._get_microwave, "Microwave door state, hinge, handle, closing direction, interior box; object inside; "
                                 "door closed.")}

    def entities(self) -> dict:
        return S.entities(self.env)

    def scene(self) -> dict:
        return S.scene(self.env, self.robot)

    def _list_objects(self) -> dict:
        out, sc = super()._list_objects(), self.scene()
        out["objects"][0].update(category=sc["obj_cat"], instance=sc["obj_inst"])
        return {**out, "language": self.raw.get_ep_meta().get("lang")}

    def features(self) -> dict:
        sc = self.scene()
        mw = sc["mw"]

        def at(p):
            return to_se3(pose(p, np.eye(3)))
        return {"obj_center": {"pose": at(sc["obj_center"]), "half_extents_m": vec(sc["obj_half"]),
                               "bottom_z": sc["obj_bottom_z"], "top_z": sc["obj_top_z"], "category": sc["obj_cat"]},
                "microwave_interior": {"pose": at(mw["int_center"]), "corners": [vec(p) for p in mw["int"]]},
                "microwave_handle": {"pose": at(mw["handle"]), "close_direction": vec(mw["close_dir"])},
                "microwave_hinge": {"pose": at(mw["hinge_pos"]), "axis": vec(mw["hinge_axis"])}}

    def _get_articulation(self, articulation_name: str = "microwave_door") -> dict:
        if articulation_name != "microwave_door":
            return {"error": "the only articulation is 'microwave_door'"}
        mw = S.microwave(self.env)
        return {"name": articulation_name, "kind": "revolute", "position_rad": mw["q"], "limits_rad": [-np.pi / 2, 0.0],
                "door_state": mw["door"], "closed_at_door_state": 0.005, "hinge_pos": vec(mw["hinge_pos"]),
                "hinge_axis": vec(mw["hinge_axis"]), "closing": "rotate about hinge_axis by +angle (towards 0)",
                "handle": vec(mw["handle"]), "close_direction": vec(mw["close_dir"]),
                "progress_closed": 1.0 - float(np.clip(mw["door"], 0.0, 1.0))}

    def _get_microwave(self) -> dict:
        return self.to_json(S.microwave(self.env))

    def condition(self, c, sc):
        if "flag" in c:   # a value per hand is read at arm_id; the microwave's own flags have no prefix
            v = {**sc["mw"], **sc}[c["flag"]]
            v = v[int(c.get("arm_id", 0))] if isinstance(v, list) else v
            return bool(v), v
        if "articulation" in c:
            a, door = c["articulation"], sc["mw"]["door"]
            return ("below" not in a or door < a["below"]) and ("above" not in a or door > a["above"]), door
        if "lifted" in c:
            return sc["obj_bottom_z"] >= float(c["lifted"]["above_z"]), sc["obj_bottom_z"]
