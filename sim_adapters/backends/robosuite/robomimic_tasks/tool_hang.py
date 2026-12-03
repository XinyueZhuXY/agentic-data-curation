"""robomimic Tool Hang (ToolHang, robosuite 1.5.1); task-specific code stops at this boundary."""

from __future__ import annotations

from typing import Any, Mapping

from sim_adapters.backends.robosuite.robomimic import RobomimicBackend


class ToolHangBackend(RobomimicBackend):
    success_flag_description = "robomimic Tool Hang (ToolHang) success predicate"
    summary_bodies = {"stand_pose": "stand_root", "frame_pose": "frame_root", "tool_pose": "tool_root"}
    summary_joints: Mapping[str, str] = {}

    def success_digest(self, env: Any) -> Mapping[str, Any]:
        return {
            "source": "ToolHang._check_success = _check_frame_assembled() and _check_tool_on_frame()",
            "terms": {
                "frame_assembled": ("ToolHang._check_frame_assembled: the stand base is upright, the end of the hook "
                                    "frame is close to the base and the frame is between the base's walls"),
                "tool_on_frame": "ToolHang._check_tool_on_frame: the tool hangs on the frame's hook",
            },
            "observable_from_state": True,
            "note": "Thresholds are in robosuite's environments/manipulation/tool_hang.py (installed version 1.5.1).",
        }
