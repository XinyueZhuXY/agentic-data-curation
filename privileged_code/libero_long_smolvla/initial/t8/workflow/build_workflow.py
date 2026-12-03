"""Builds workflow.json and the checkpoint sidecars with the installed GAP builder.

Run:  venv_gl/bin/python workflow/build_workflow.py
"""
from pathlib import Path

from gap.builder import END, START, Ref, Subgraph, Workflow

HERE = Path(__file__).resolve().parent

# ---------------------------------------------------------------- survey
survey = Subgraph(name="survey", skill="perceiving-objects-by-height")
survey.add_node("observe", type="tool", tool="robot.get_observation", inputs={})
survey.add_node("support", type="script", script="scripts/survey/perceive_support.py", inputs={
    "observation": Ref("observe"), "camera_name": "agentview",
    "roi_center": [0.66, 0.0, -0.012], "roi_radius_m": 0.45,
})
survey.add_node("pots", type="script", script="scripts/survey/perceive_by_height.py", inputs={
    "observation": Ref("observe"), "camera_name": "agentview",
    "plane_point": Ref("support.plane_point"), "plane_normal": Ref("support.plane_normal"),
    "min_height_m": 0.07, "max_height_m": 0.20,
    "roi_center": [0.66, 0.0, -0.012], "roi_radius_m": 0.45,
    "min_points": 300, "max_footprint_m": 0.25, "open_px": 1,
})
survey.add_node("locate", type="script", script="scripts/survey/locate_targets.py", inputs={
    "observation": Ref("observe"), "camera_name": "agentview",
    "plane_point": Ref("support.plane_point"), "plane_normal": Ref("support.plane_normal"),
    "candidates": Ref("pots.candidates"),
})
survey.add_exit("found")
survey.add_edge(START, "observe")
survey.add_edge("observe", "support")
survey.add_edge("support", "pots")
survey.add_edge("pots", "locate")
survey.add_edge("locate", "found")
survey.add_edge("found", END)
survey.set_outputs(
    first_knob=Ref("locate.first_knob"), second_knob=Ref("locate.second_knob"),
    first_slot=Ref("locate.first_slot"), second_slot=Ref("locate.second_slot"),
    table_z=Ref("locate.table_z"),
)
survey.set_on_error("not_found")


def grasp_sg(tag: str) -> Subgraph:
    """grasping-direct-ik flow, with the grasp pose built on the lid knob instead of an OBB fan."""
    sg = Subgraph(name=f"grasp_{tag}", skill="grasping-direct-ik")
    sg.add_input(f"{tag}_knob", type_name="Vec3")
    sg.add_node("open", type="tool", tool="robot.open_gripper", inputs={"settle_steps": 15})
    sg.add_node("compute_grasp", type="script", script="scripts/grasp/knob_grasp_pose.py", inputs={
        "knob": Ref(f"in.{tag}_knob"), "close_heading_deg": 0.0})
    sg.add_node("compute_align", type="script", script="scripts/grasp/compute_align_pose.py", inputs={
        "grasp_pose": Ref("compute_grasp.grasp_pose"), "target_obb": Ref("compute_grasp.knob_obb"),
        "clearance": 0.08})
    sg.add_node("rotate_align", type="script", script="scripts/grasp/execute_grasp_align.py", inputs={
        "pose": Ref("compute_align.align_pose")})
    sg.add_node("descend", type="script", script="scripts/grasp/descend.py", inputs={
        "grasp_pose": Ref("compute_grasp.grasp_pose")})
    sg.add_node("close", type="tool", tool="robot.close_gripper", inputs={"settle_steps": 25})
    sg.add_exit("grasped")
    for a, b in [(START, "open"), ("open", "compute_grasp"), ("compute_grasp", "compute_align"),
                 ("compute_align", "rotate_align"), ("rotate_align", "descend"), ("descend", "close"),
                 ("close", "grasped"), ("grasped", END)]:
        sg.add_edge(a, b)
    sg.set_outputs(**{f"{tag}_grasp_ee": Ref("descend.ee_pose_at_grasp")})
    sg.set_on_error("failed")
    return sg


def place_sg(tag: str, lift_m: float) -> Subgraph:
    """transporting-objects surface drop: lift + lateral (waypoint_move), lower onto the plate, release."""
    sg = Subgraph(name=f"place_{tag}", skill="transporting-objects")
    sg.add_input(f"{tag}_knob", type_name="Vec3")
    sg.add_input(f"{tag}_slot", type_name="Vec3")
    sg.add_input(f"{tag}_grasp_ee", type_name="Se3Pose")
    sg.add_input("table_z", type_name="float")
    sg.add_node("compute_drop", type="script", script="scripts/place/drop_xy.py", inputs={
        "slot": Ref(f"in.{tag}_slot"), "ee_pose_at_grasp": Ref(f"in.{tag}_grasp_ee"),
        "knob": Ref(f"in.{tag}_knob"), "lift_m": lift_m})
    sg.add_node("move_above", type="script", script="scripts/place/waypoint_move.py", inputs={
        "drop_x": Ref("compute_drop.drop_x"), "drop_y": Ref("compute_drop.drop_y"),
        "drop_rotation": Ref(f"in.{tag}_grasp_ee.rotation"), "safe_height": Ref("compute_drop.safe_height")})
    sg.add_node("lower", type="script", script="scripts/place/lower.py", inputs={
        "slot": Ref(f"in.{tag}_slot"), "ee_pose_at_grasp": Ref(f"in.{tag}_grasp_ee"),
        "table_z": Ref("in.table_z")})
    sg.add_node("release", type="script", script="scripts/place/release.py", inputs={
        "place_position": Ref("lower.place_position"), "settle_steps": 12})
    sg.add_exit("placed")
    for a, b in [(START, "compute_drop"), ("compute_drop", "move_above"), ("move_above", "lower"),
                 ("lower", "release"), ("release", "placed"), ("placed", END)]:
        sg.add_edge(a, b)
    sg.set_on_error("blocked")
    return sg


wf = Workflow(name="moka_pots_on_stove",
              description="Put both moka pots on the stove: survey by depth, grasp each by its lid knob, "
                          "stand them side by side on the burner.")
subgraphs = [survey, grasp_sg("first"), place_sg("first", 0.10), grasp_sg("second"), place_sg("second", 0.23)]
for sg in subgraphs:
    wf.add_subgraph(sg)
    wf.add_node(sg.name, type="subgraph", ref=sg.name)
wf.add_node("success", type="end", status="success")
wf.add_node("failure", type="end", status="failure")
wf.add_edge(START, "survey")
wf.add_conditional_edges("survey", {"found": "grasp_first", "not_found": "failure"}, router_field="exit")
wf.add_conditional_edges("grasp_first", {"grasped": "place_first", "failed": "failure"}, router_field="exit")
wf.add_conditional_edges("place_first", {"placed": "grasp_second", "blocked": "failure"}, router_field="exit")
wf.add_conditional_edges("grasp_second", {"grasped": "place_second", "failed": "failure"}, router_field="exit")
wf.add_conditional_edges("place_second", {"placed": "success", "blocked": "failure"}, router_field="exit")
wf.save(HERE / "workflow.json")
print("saved", HERE / "workflow.json")

# ---------------------------------------------------------------- checkpoints
# Evaluator-side only: privileged ground truth checked when a subgraph exits.
CK_HEADER = '''"""Checkpoint sidecar for subgraph `{sg}` (evaluator-side diagnostics only)."""

from __future__ import annotations

import numpy as np

from gap.runtime.verify import Checkpoint as _Checkpoint


def _pots(w):
    return [b for b in (w.body(n) for n in w.body_names()) if "moka_pot" in b.name and not b.is_region]


def _scene(w, o):
    d = {{}}
    for n in w.body_names():
        if any(k in n for k in ("moka", "stove", "finger", "cook")):
            b = w.body(n)
            d[n] = {{"pos": np.round(b.position, 4).tolist(), "quat": np.round(b.quaternion_wxyz, 4).tolist(),
                    "lo": np.round(b.aabb_lower, 4).tolist(), "hi": np.round(b.aabb_upper, 4).tolist(),
                    "contacts": sorted(b.contacts)[:12]}}
    d["articulations"] = {{a: round(float(w.articulation(a).position), 4) for a in w.articulation_names()}}
    r = w.robot()
    d["ee"] = np.round(r.ee_position, 4).tolist()
    d["grip"] = round(float(r.gripper_open_fraction), 4)
    held = w.held_body()
    d["held"] = held.name if held is not None else None
    d["outputs"] = {{k: v for k, v in (o or {{}}).items() if isinstance(v, (dict, float, int))}}
    return d

'''

CHECKS = {
    "survey": '''
def _knobs_on_pots(w, o):
    pots = _pots(w)
    for key in ("first_knob", "second_knob"):
        k = o.get(key)
        if not k:
            return False
        xy = np.array([k["x"], k["y"]])
        if min(np.linalg.norm(p.position[:2] - xy) for p in pots) > 0.012:
            return False
    return True


CHECKPOINTS = [_Checkpoint(name="knobs_on_pot_axes", subgraph="survey", predicate=_knobs_on_pots,
                           diagnostics_fn=_scene, validate=True,
                           rationale="each perceived knob lies within 12 mm of a pot's true axis")]
''',
    "grasp": '''
def _held(w, o):
    h = w.held_body()
    return h is not None and "moka_pot" in h.name


CHECKPOINTS = [_Checkpoint(name="pot_held_lifted", subgraph="{sg}", predicate=_held, diagnostics_fn=_scene,
                           validate=True, rationale="a moka pot is in the closed hand")]
''',
    "place": '''
def _on_plate(w, o):
    # a pot standing on the burner plate has its base 30 mm above the table (body origin z ~0.085)
    stove = w.body("flat_stove_1")
    ok = [p for p in _pots(w) if abs(float(p.position[2]) - 0.0846) < 0.006
          and stove.aabb_lower[0] < p.position[0] < stove.aabb_upper[0]
          and stove.aabb_lower[1] < p.position[1] < stove.aabb_upper[1]]
    return len(ok) >= {need} and w.held_body() is None


CHECKPOINTS = [_Checkpoint(name="pots_on_plate", subgraph="{sg}", predicate=_on_plate, diagnostics_fn=_scene,
                           validate=True, rationale="the released pot(s) rest on the burner plate")]
''',
}

for sg in subgraphs:
    kind = sg.name.split("_")[0]
    need = 1 if sg.name.endswith("first") else 2
    body = CK_HEADER.format(sg=sg.name) + CHECKS[kind].replace("{sg}", sg.name).replace("{need}", str(need))
    (HERE / "checkpoints" / f"{sg.name}.py").write_text(body)
print("checkpoints written")
