"""The privileged simulator tools every sim_adapters backend implements: names, arguments, results and conditions.

One small read-only set, the same on every simulator and robot. It is what the core privileged skills
(`profiles.CORE_PRIVILEGED_SKILLS`) read the scene through. Every tool only reads the simulator: none steps,
resets, edits or records it. The shared implementation is `sim_adapters/privileged.py` (a backend supplies a
`SceneProvider`); this module is data only (standard library), so any interpreter can import it.

Conventions, for every tool and backend:

* frame: the backend's connector world frame (the frame `robot.go_to_pose` takes), z up, metres. `frame` is
  `"world"`; `frame_convention` names the concrete basis.
* quaternions are `{"x", "y", "z", "w"}` dicts; vectors are `{"x", "y", "z"}` dicts.
* an OBB is `{"center", "extent", "orientation"}`; `extent` is the HALF size along the box's own axes.
* `grasp_yaw` is in degrees: the heading `atan2(y, x)` of the box's longest axis among the two that are not the
  entity's up axis (its own axis that pointed most nearly up when the episode started), folded into (-90, 90]
  because a box axis and its negation are the same axis.
* an entity is a scene object or fixture the backend lists; names are resolved exactly, case-insensitively, by
  substring either way, then by shared words, and only when the match is unique (an ambiguous or unknown name is a
  `ToolError` listing the names that resolve).
* `kind` is `"object"` (movable: a hand can carry it away), `"articulation"` (fixed, with a prismatic or revolute
  degree of freedom) or `"fixture"`.
* parts are an entity's own bodies or links (empty for a single rigid body); features are its named collision
  geometries (shapes, geoms), else its parts; articulations are its prismatic and revolute joints.
* every result carries `"source": "privileged"`. A backend may add fields to a result; it never drops or renames
  one listed here.
"""

from __future__ import annotations

VEC3 = {"x": "float", "y": "float", "z": "float"}
QUAT = {"x": "float", "y": "float", "z": "float", "w": "float"}
POSE = {"position": VEC3, "rotation": QUAT}
OBB = {"center": VEC3, "extent": VEC3, "orientation": QUAT}
ARTICULATION = {
    "name": "str", "entity": "str", "parent": "str", "child": "str", "kind": "prismatic | revolute",
    "axis": VEC3, "pivot": VEC3, "position": "float (m or rad)", "velocity": "float | None",
    "lower": "float | None", "upper": "float | None", "progress": "float in [0, 1] | None (no finite limits)",
    "units": "m | rad", "frame": "world", "frame_convention": "str", "source": "privileged",
}
ENTITY = {
    "name": "str", "kind": "object | articulation | fixture", "movable": "bool", "pose": POSE, "obb": OBB,
    "velocity": "{linear: VEC3, angular: VEC3} | None", "parts": "[str]", "features": "[str]",
    "articulations": "[str]", "frame": "world", "frame_convention": "str", "source": "privileged",
}

#: name -> {"summary", "args": {arg: (type, default or REQUIRED)}, "returns": shape}
REQUIRED = "required"
TOOLS: dict[str, dict] = {
    "sim.list_objects": {
        "summary": "Every entity the other tools resolve, with its kind, whether it is movable, its position, its "
                   "parts and its features.",
        "args": {},
        "returns": {"objects": [{"name": "str", "kind": "str", "movable": "bool", "position": VEC3,
                                 "parts": "[str]", "features": "[str]"}],
                    "frame": "world", "frame_convention": "str", "source": "privileged"},
    },
    "sim.get_object_pose": {
        "summary": "One entity's pose (its root body's origin).",
        "args": {"object_name": ("str", REQUIRED)},
        "returns": {"name": "str", "pose": POSE, "frame": "world", "frame_convention": "str", "source": "privileged"},
    },
    "sim.get_object_obb": {
        "summary": "One entity's oriented bounding box of its collision geometry (half extents) and grasp yaw.",
        "args": {"object_name": ("str", REQUIRED)},
        "returns": {"name": "str", "obb": OBB, "grasp_yaw": "float (deg)", "frame": "world",
                    "frame_convention": "str", "source": "privileged"},
    },
    "sim.get_part_obb": {
        "summary": "The oriented bounding box of one part (body or link) of an entity.",
        "args": {"object_name": ("str", REQUIRED), "part_name": ("str", REQUIRED)},
        "returns": {"name": "str", "parent": "str", "object": "str", "obb": OBB, "grasp_yaw": "float (deg)",
                    "frame": "world", "frame_convention": "str", "source": "privileged"},
    },
    "sim.list_features": {
        "summary": "The named geometric features of one entity.",
        "args": {"entity": ("str", REQUIRED)},
        "returns": {"entity": "str", "features": "[str]", "source": "privileged"},
    },
    "sim.get_feature": {
        "summary": "One feature as a SceneFeature (pose, OBB), with a FunctionalFeature when `kind` is a functional "
                   "kind (loop, shaft, handle, tip, aperture, surface, region).",
        "args": {"entity": ("str", REQUIRED), "feature": ("str", REQUIRED), "kind": ("str", "part"),
                 "axis": ("str", "long"), "axis_sign": ("int", 1), "radius_inner": ("float", 0.0),
                 "insertion_depth": ("float", 0.0)},
        "returns": {"feature": {"name": "str", "parent": "str", "kind": "str", "pose": POSE, "obb": OBB,
                                "frame": "world", "source": "privileged",
                                "functional": "FunctionalFeature (functional kinds only)"}},
    },
    "sim.get_entity_state": {
        "summary": "One entity as a SceneEntity: kind, movable, pose, OBB, velocity, parts, features, articulations.",
        "args": {"entity": ("str", REQUIRED)},
        "returns": {"entity": ENTITY},
    },
    "sim.list_articulations": {
        "summary": "Every prismatic or revolute degree of freedom of one entity, or of the scene.",
        "args": {"entity": ("str", "")},
        "returns": {"entity": "str | None", "articulations": [ARTICULATION], "source": "privileged"},
    },
    "sim.get_articulation": {
        "summary": "One articulation's live state: kind, world axis and pivot, limits, position, progress.",
        "args": {"entity": ("str", REQUIRED), "articulation": ("str", "")},
        "returns": {"articulation": ARTICULATION},
    },
    "sim.evaluate_condition": {
        "summary": "Evaluate one condition (see CONDITIONS) on the live state.",
        "args": {"condition": ("Condition", REQUIRED)},
        "returns": {"satisfied": "bool", "condition": "Condition", "diagnostics": "dict", "step": "int",
                    "frame": "world", "source": "privileged"},
    },
    "sim.get_success": {
        "summary": "The task's own success check right now, and the backend's step count.",
        "args": {},
        "returns": {"success": "bool", "frames": "int", "source": "privileged"},
    },
}
SPEC_TOOLS = frozenset(TOOLS)

#: The condition grammar of `sim.evaluate_condition`: a condition is a one-key mapping {head: arguments}; a list is
#: `all` of its items. head -> {argument: default or REQUIRED}.
CONDITIONS: dict[str, dict] = {
    "all": {"(list of conditions)": REQUIRED},
    "any": {"(list of conditions)": REQUIRED},
    "not": {"(one condition)": REQUIRED},
    # the entity is grasped (both fingers in contact), by `arm` or by any arm
    "holding": {"entity": REQUIRED, "arm": ""},
    # `a` touches `b` (entity names; "robot" = any robot link), or touches anything when `b` is empty
    "touching": {"a": REQUIRED, "b": ""},
    # the entity's box centre is inside the container's box footprint (container frame, horizontal axes, plus
    # tolerance_m), its bottom no lower than the container's bottom, its centre no higher than the container's top
    "inside": {"entity": REQUIRED, "container": REQUIRED, "require_contact": False, "tolerance_m": 0.0},
    # the entity's box centre is over the support's footprint (plus tolerance_m unless strict), its bottom within
    # tolerance_m above the support's top and its centre above the support's centre; strict also needs contact
    "on": {"entity": REQUIRED, "support": REQUIRED, "tolerance_m": 0.02, "strict": False},
    # distance between the entity's box centre and a reference entity's box centre (or a position), over `axes`
    "near": {"entity": REQUIRED, "reference": None, "position": None, "distance_m": 0.02, "axes": "xyz"},
    # linear (and, when given, angular) speed of the entity's root body at most the thresholds
    "settled": {"entity": REQUIRED, "linear_m_s": 0.02, "angular_rad_s": None},
    # an articulation's progress (0..1) or position compared with a target: at_least, at_most or near (tolerance)
    "articulation": {"entity": REQUIRED, "articulation": "", "progress": None, "position": None,
                     "comparison": "at_least", "tolerance": 0.02},
    # the entity's up axis (see grasp_yaw) within max_tilt_deg of world +z
    "upright": {"entity": REQUIRED, "max_tilt_deg": 15.0},
    # the task's own success check (also spelled task_success)
    "success": {},
}
CONDITION_HEADS = frozenset(CONDITIONS) | {"task_success"}


def check_result(tool: str, result: dict) -> list[str]:
    """The fields of TOOLS[tool]["returns"] (top level and one level down) that `result` lacks."""
    missing: list[str] = []
    spec = TOOLS[tool]["returns"]
    for key, shape in spec.items():
        if key not in result:
            if key == "functional":
                continue
            missing.append(key)
            continue
        value = result[key]
        if isinstance(shape, dict) and isinstance(value, dict):
            missing += [f"{key}.{sub}" for sub in shape if sub not in value and sub != "functional"]
        elif isinstance(shape, list) and shape and isinstance(shape[0], dict) and isinstance(value, list):
            for row in value[:1]:
                missing += [f"{key}[].{sub}" for sub in shape[0] if sub not in row]
    return missing
