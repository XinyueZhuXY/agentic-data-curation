"""Read-only privileged ``sim.*`` tools for the SimScale connector: the shared tools of sim_adapters/privileged_spec.py
(implementation: sim_adapters/privileged.py, over the `YamScene` provider below). Registered on every connector; the
runtime hides and refuses every ``sim.*`` tool under the ``vision`` graph profile. Quaternions xyzw; world frame.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from . import kin

FRAME = "world (z up, table top z = 0.7517 m, robots at x = 0.2525 facing +x)"
NAMES = ("pot", "cooktop")


def _vec3(v: Any) -> dict[str, float]:
    a = np.asarray(v, dtype=np.float64).reshape(-1)
    return {k: float(a[i]) for i, k in enumerate("xyz")}


def _xyzw(wxyz) -> dict[str, float]:
    w, x, y, z = (float(c) for c in wxyz)
    return {"x": x, "y": y, "z": z, "w": w}


class YamPrivileged:
    def __init__(self, episode: Any) -> None:
        self.ep = episode
        self.size = {}
        import yam_env
        for n in NAMES:
            p = yam_env.DATA_ROOT / "objects" / yam_env.ASSET[n] / "asset_size.json"
            s = json.loads(Path(p).read_text())["size"]
            self.size[n] = np.array([s["x"], s["y"], s["z"]], float)

    def resolve(self, tool: str, name: str) -> str:
        from gap_core.errors import ToolError
        low = str(name).lower()
        for n in NAMES:
            if n in low or low in n:
                return n
        raise ToolError(tool, f"could not resolve {name!r}; scene objects: {list(NAMES)}")

    def list_objects(self) -> dict[str, Any]:
        objs = [{"name": n, "kind": "object", "movable": True, "position": _vec3(self.ep.object_pose(n)[0]),
                 "parts": [], "features": []} for n in NAMES]
        return {"objects": objs, "frame": "world", "frame_convention": FRAME, "source": "privileged"}

    def get_object_pose(self, object_name: str) -> dict[str, Any]:
        n = self.resolve("sim.get_object_pose", object_name)
        p, q = self.ep.object_pose(n)
        up = kin.quat_to_mat(q)[:, 2]
        return {"name": n, "pose": {"position": _vec3(p), "rotation": _xyzw(q)},
                "tilt_deg": round(math.degrees(math.acos(float(np.clip(up[2], -1, 1)))), 2),
                "frame": "world", "frame_convention": FRAME, "source": "privileged"}

    def get_object_obb(self, object_name: str, handle_frac: float = 0.0) -> dict[str, Any]:
        del handle_frac
        n = self.resolve("sim.get_object_obb", object_name)
        p, q = self.ep.object_pose(n)
        R = kin.quat_to_mat(q)
        half = self.size[n] / 2.0
        long_i = 0 if half[0] >= half[1] else 1
        axis = R[:, long_i]
        return {"name": n, "obb": {"center": _vec3(p), "extent": _vec3(half), "orientation": _xyzw(q)},
                "note": "asset_size.json bounding box about the object's root (its center)",
                "grasp_yaw": math.degrees(math.atan2(float(axis[1]), float(axis[0]))),
                "frame": "world", "frame_convention": FRAME, "source": "privileged"}

    def get_success(self) -> dict[str, Any]:
        out = {"success": bool(self.ep.success()), "frames": int(self.ep.frames), "source": "privileged"}
        if not self.ep.done:
            out.update(self.ep.stage_flags())
        return out


class YamScene:
    """The scene provider of the shared privileged tools (sim_adapters/privileged.py) over one SimScale episode.

    Boxes are each asset's asset_size.json box about its root (the object's centre); velocities are Isaac Lab's
    root velocities; grasps are SimScale's own per-arm grasp detection (`robot.is_grasping`), which reports a grasp of
    the pot (the one graspable object). This environment exposes no contact sensors, so `touching` and the contact
    parts of `inside` / `on` (`require_contact`, `strict`) are refused rather than guessed.
    """

    frame_convention = FRAME

    def __init__(self, pv: YamPrivileged) -> None:
        self.pv = pv
        self.ep = pv.ep

    def names(self) -> list[str]:
        return list(NAMES)

    def movable(self, name: str) -> bool:
        return True

    def pose(self, name: str):
        p, q = self.ep.object_pose(name)
        return np.asarray(p, dtype=np.float64), np.asarray(q, dtype=np.float64)

    def box(self, name: str):
        p, q = self.pose(name)
        return p, self.pv.size[name] / 2.0, q

    def start_orientation(self, name: str):
        return None

    def parts(self, name: str) -> list[str]:
        return []

    def part_box(self, name: str, part: str):
        return None

    def features(self, name: str) -> list[str]:
        return []

    def feature_box(self, name: str, feature: str):
        return None

    def articulations(self, name: str) -> list[str]:
        return []

    def articulation(self, name: str, articulation: str):
        raise KeyError(articulation)

    def velocity(self, name: str):
        data = self.ep.env.scene[name].data
        return (np.asarray(data.root_lin_vel_w[0].cpu().numpy(), dtype=np.float64),
                np.asarray(data.root_ang_vel_w[0].cpu().numpy(), dtype=np.float64))

    def touching(self, a: str, b: str | None):
        return None

    def arms(self) -> list[str]:
        return ["left", "right"]

    def holding(self, name: str, arm: str = "") -> dict[str, bool]:
        left, right = self.ep.env.robot.is_grasping()
        held = name == "pot"
        return {"left": held and bool(left[0]), "right": held and bool(right[0])}

    def success(self) -> bool:
        return bool(self.ep.success())

    def step(self) -> int:
        return int(self.ep.frames)

    def success_detail(self) -> dict[str, Any]:
        return {} if self.ep.done else dict(self.ep.stage_flags())

    def extra_condition(self, head: str, args: Any):
        return None


def register(connector: Any, rc) -> None:
    """Register the shared read-only privileged tools (sim_adapters/privileged_spec.py) through the connector's
    wrapper ``rc``; the runtime hides and refuses every sim.* tool under the vision profile."""
    from sim_adapters.privileged import PrivilegedTools
    from sim_adapters.privileged_spec import TOOLS

    pv = YamPrivileged(connector.episode)
    connector._privileged = pv
    tools = PrivilegedTools(YamScene(pv))  # type: ignore[arg-type]
    connector._privileged_tools = tools
    try:
        tools.remember_start()                 # the orientations at build time (the scene was just reset)
    except Exception:  # noqa: BLE001 - recorded on first use instead
        pass
    for name, fn in tools.functions().items():
        rc(name, fn, TOOLS[name]["summary"])
