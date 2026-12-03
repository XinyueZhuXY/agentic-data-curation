"""Robot calibration errors. The backend applies them to the kinematics the policy is told about.

Each declares a `needs` capability; a backend that cannot apply one refuses the preset.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from sim_adapters.perturb.base import Cameras, Perturbation, describe_rigid, rigid
from sim_adapters.perturb.registry import register


@register("tcp_offset")
class TcpOffset(Perturbation):
    """The reported tool pose is off by a fixed rigid error (tool frame); wrist cameras inherit it."""

    needs = ("tcp_offset",)

    def __init__(self, trans_m: float, rot_deg: float):
        super().__init__(trans_m=trans_m, rot_deg=rot_deg)

    def draw(self, rng: np.random.Generator, cameras: Cameras) -> dict[str, Any]:
        return {"E": rigid(rng, self.params["trans_m"], self.params["rot_deg"])}

    def robot(self, draw: Mapping[str, Any]) -> dict[str, Any]:
        return {"tcp_offset": draw["E"]}

    def summary(self, draw: Mapping[str, Any]) -> Any:
        return describe_rigid(draw["E"])


@register("joint_encoders")
class JointEncoders(Perturbation):
    """Each reported joint angle is off by a fixed U(+-max_rad); FK, IK and wrist poses inherit it."""

    needs = ("joint_encoders",)

    def __init__(self, max_rad: float, arms: int = 1, joints: int = 6):
        super().__init__(max_rad=max_rad, arms=arms, joints=joints)

    def draw(self, rng: np.random.Generator, cameras: Cameras) -> dict[str, Any]:
        m = self.params["max_rad"]
        return {arm: rng.uniform(-m, m, self.params["joints"]) for arm in range(self.params["arms"])}

    def robot(self, draw: Mapping[str, Any]) -> dict[str, Any]:
        return {"joint_offsets": dict(draw)}

    def summary(self, draw: Mapping[str, Any]) -> Any:
        return {str(arm): [round(float(v), 4) for v in offset] for arm, offset in draw.items()}


@register("base_pose")
class BasePose(Perturbation):
    """An arm's base, in the robot's own model, is off by a fixed rigid error (bimanual calibration)."""

    needs = ("base_pose",)

    def __init__(self, trans_m: float, rot_deg: float, arm: int = 1):
        super().__init__(trans_m=trans_m, rot_deg=rot_deg, arm=arm)

    def draw(self, rng: np.random.Generator, cameras: Cameras) -> dict[str, Any]:
        return {"E": rigid(rng, self.params["trans_m"], self.params["rot_deg"])}

    def robot(self, draw: Mapping[str, Any]) -> dict[str, Any]:
        return {"base_pose": {self.params["arm"]: draw["E"]}}

    def summary(self, draw: Mapping[str, Any]) -> Any:
        return {f"arm_{self.params['arm']}": describe_rigid(draw["E"])}
