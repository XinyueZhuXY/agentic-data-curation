"""Author workflow.json (and checkpoint sidecars) with the installed GAP builder.

Run:  python build_workflow.py
"""
import math
from pathlib import Path

import numpy as np

from gap.builder import END, START, Ref, Subgraph, Workflow

HERE = Path(__file__).resolve().parent
TABLE_Z = -0.112          # nominal table top in the robot-base frame (only seeds the pod search ROI height)

# ---------------------------------------------------------------- perceive_scene
perceive = Subgraph(name="perceive_scene", skill="generic")
perceive.add_node("observe", type="tool", tool="robot.get_observation")
perceive.add_node("locate_machine", type="script", script="scripts/perceive_scene/locate_machine.py",
                  inputs={"observation": Ref("observe"), "camera_names": ["agentview", "frontview"]})
# the table under the pod's side of the workspace, from the view that looks down on it
# (frontview also sees the floor, so its own lowest-peak fit would pick the floor)
perceive.add_node("fit_table", type="script", script="scripts/perceive_scene/perceive_support.py",
                  inputs={"observation": Ref("observe"), "camera_name": "agentview",
                          "roi_center": [0.49, 0.235, TABLE_Z], "roi_radius_m": 0.25})
for cam in ("agentview", "frontview"):
    perceive.add_node(f"perceive_pod_{cam}", type="script", script="scripts/perceive_scene/perceive_by_height.py",
                      inputs={"observation": Ref("observe"), "camera_name": cam,
                              "plane_point": Ref("fit_table.plane_point"),
                              "plane_normal": Ref("fit_table.plane_normal"),
                              "min_height_m": 0.015, "max_height_m": 0.075,
                              "roi_center": [0.49, 0.235, TABLE_Z], "roi_radius_m": 0.19,
                              "max_footprint_m": 0.12, "min_points": 40, "select": "largest"})
perceive.add_node("refine_pod", type="script", script="scripts/perceive_scene/refine_pod.py",
                  inputs={"observation": Ref("observe"),
                          "views": [Ref("perceive_pod_agentview"), Ref("perceive_pod_frontview")],
                          "plane_point": Ref("fit_table.plane_point"), "plane_normal": Ref("fit_table.plane_normal")})
perceive.add_exit("found")
perceive.add_edge(START, "observe")
perceive.add_edge("observe", "locate_machine")
perceive.add_edge("locate_machine", "fit_table")
perceive.add_edge("fit_table", "perceive_pod_agentview")
perceive.add_edge("perceive_pod_agentview", "perceive_pod_frontview")
perceive.add_edge("perceive_pod_frontview", "refine_pod")   # no pod blob in any view -> refine_pod raises -> not_found
perceive.add_edge("refine_pod", "found")
perceive.add_edge("found", END)
perceive.set_on_error("not_found")
perceive.set_outputs(
    holder_center=Ref("locate_machine.holder_center"),
    rim_z=Ref("locate_machine.rim_z"),
    machine_yaw=Ref("locate_machine.yaw_rad"),
    hand_yaw=Ref("locate_machine.hand_yaw"),
    pod_obb=Ref("refine_pod.pod_obb"),
    pod_top=Ref("refine_pod.pod_top"),
    pod_height=Ref("refine_pod.pod_height_m"),
)

# ---------------------------------------------------------------- grasp_pod
grasp = Subgraph(name="grasp_pod", skill="generic")
grasp.add_input("pod_top", type_name="Vec3")
grasp.add_input("pod_obb", type_name="OrientedBoundingBox")
grasp.add_input("hand_yaw", type_name="float")
# open the jaws without waiting: they finish opening during the move to the hover pose
grasp.add_node("open", type="tool", tool="robot.set_grip", inputs={"fraction": 1.0, "settle_steps": 0})
grasp.add_node("compute_align", type="script", script="scripts/grasp_pod/compute_align_pose.py",
               inputs={"pod_top": Ref("in.pod_top"), "hand_yaw": Ref("in.hand_yaw")})
grasp.add_node("rotate_align", type="script", script="scripts/grasp_pod/go_pose.py",
               inputs={"pose": Ref("compute_align.align_pose"), "tolerance": 0.004, "max_steps": 80})
grasp.add_node("descend", type="script", script="scripts/grasp_pod/go_pose.py",
               inputs={"pose": Ref("compute_align.grasp_pose"), "tolerance": 0.003, "max_steps": 40,
                       "max_err_m": 0.012})
grasp.add_node("center", type="script", script="scripts/grasp_pod/center_on_pod.py",
               inputs={"pod_top": Ref("in.pod_top"), "rotation": Ref("compute_align.grasp_pose.rotation")})
grasp.add_node("observe", type="tool", tool="robot.get_observation")
# close only once the arm is at rest, and only for as long as the fingers move
grasp.add_node("close", type="script", script="scripts/grasp_pod/grip_and_hold.py",
               inputs={"fraction": 0.0})
grasp.add_node("check_grasp", type="script", script="scripts/grasp_pod/check_grasp.py",
               inputs={"pod_top": Ref("in.pod_top"), "ee_pose_at_grasp": Ref("observe.arms.0.ee_pose")})
grasp.add_exit("grasped")
for a, b in [(START, "open"), ("open", "compute_align"), ("compute_align", "rotate_align"),
             ("rotate_align", "descend"), ("descend", "center"), ("center", "observe"), ("observe", "close"),
             ("close", "check_grasp"), ("check_grasp", "grasped"), ("grasped", END)]:
    grasp.add_edge(a, b)
grasp.set_on_error("failed")
grasp.set_outputs(
    ee_pose_at_grasp=Ref("observe.arms.0.ee_pose"),
    grasp_pose=Ref("compute_align.grasp_pose"),
    pod_in_hand=Ref("check_grasp.pod_in_hand"),
)

# ---------------------------------------------------------------- insert_pod
insert = Subgraph(name="insert_pod", skill="generic")
insert.add_input("holder_center", type_name="Vec3")
insert.add_input("rim_z", type_name="float")
insert.add_input("pod_in_hand", type_name="Vec3")
insert.add_input("pod_height", type_name="float")
insert.add_input("grasp_pose", type_name="Se3Pose")
insert.add_node("plan_insert", type="script", script="scripts/insert_pod/plan_insert.py",
                inputs={"holder_center": Ref("in.holder_center"), "rim_z": Ref("in.rim_z"),
                        "pod_in_hand": Ref("in.pod_in_hand"), "pod_height": Ref("in.pod_height"),
                        "grasp_pose": Ref("in.grasp_pose")})
insert.add_node("transport", type="script", script="scripts/insert_pod/transport.py",
                inputs={"transit_pose": Ref("plan_insert.transit_pose")})
insert.add_node("register", type="script", script="scripts/insert_pod/register_held_pod.py",
                inputs={"pod_in_hand": Ref("in.pod_in_hand"), "pod_height": Ref("in.pod_height")})
insert.add_node("align", type="script", script="scripts/insert_pod/align_over_holder.py",
                inputs={"holder_center": Ref("in.holder_center"), "rim_z": Ref("in.rim_z"),
                        "pod_off": Ref("register.pod_off"), "rotation": Ref("in.grasp_pose.rotation")})
insert.add_node("descend", type="script", script="scripts/insert_pod/descend_insert.py",
                inputs={"command_pose": Ref("align.command_pose"), "pod_off": Ref("align.pod_off"),
                        "rim_z": Ref("in.rim_z")})
insert.add_node("release", type="script", script="scripts/insert_pod/grip_and_hold.py",
                inputs={"fraction": 1.0})
insert.add_node("retreat", type="script", script="scripts/insert_pod/go_pose.py",
                inputs={"pose": Ref("plan_insert.transit_pose"), "tolerance": 0.008, "max_steps": 30,
                        "max_err_m": 0.05})
insert.add_node("verify", type="script", script="scripts/insert_pod/verify_insert.py",
                inputs={"holder_center": Ref("in.holder_center"), "rim_z": Ref("in.rim_z")})
insert.add_exit("inserted")
for a, b in [(START, "plan_insert"), ("plan_insert", "transport"), ("transport", "register"), ("register", "align"),
             ("align", "descend"), ("descend", "release"), ("release", "retreat"),
             ("retreat", "verify"), ("verify", "inserted"), ("inserted", END)]:
    insert.add_edge(a, b)
insert.set_on_error("failed")

# ---------------------------------------------------------------- close_lid
lid = Subgraph(name="close_lid", skill="generic")
lid.add_input("holder_center", type_name="Vec3")
lid.add_input("rim_z", type_name="float")
lid.add_input("machine_yaw", type_name="float")
lid.add_input("hand_yaw", type_name="float")
lid.add_node("plan_push", type="script", script="scripts/close_lid/plan_lid_push.py",
             inputs={"holder_center": Ref("in.holder_center"), "rim_z": Ref("in.rim_z"),
                     "machine_yaw": Ref("in.machine_yaw"), "hand_yaw": Ref("in.hand_yaw")})
lid.add_node("close_fingers", type="tool", tool="robot.set_grip", inputs={"fraction": 0.0, "settle_steps": 0})
lid.add_node("push", type="script", script="scripts/close_lid/push_lid.py",
             inputs={k: Ref(f"plan_push.{k}") for k in
                     ("over_pose", "behind_pose", "sweep_pose", "front_pose", "press_pose", "clear_pose")})
lid.add_node("verify", type="script", script="scripts/close_lid/verify_lid.py",
             inputs={"holder_center": Ref("in.holder_center"), "rim_z": Ref("in.rim_z")})
lid.add_exit("closed")
lid.add_exit("still_open")
for a, b in [(START, "plan_push"), ("plan_push", "close_fingers"), ("close_fingers", "push"),
             ("push", "verify"), ("closed", END), ("still_open", END)]:
    lid.add_edge(a, b)
lid.add_conditional_edges("verify", {"closed": "closed", "open": "still_open"}, router_field="route")
lid.set_on_error("failed")


# ---------------------------------------------------------------- checkpoints (diagnostic, evaluator-side)
# Each block is re-executed standalone by the checkpoint sidecar, so it builds its own ``sg``. The
# predicates read the privileged World snapshot the harness takes at subgraph exit (robot base frame)
# and never feed the policy; they say which phase went wrong when an episode fails.
CP_HELPERS = """
def _body(world, *frags):
    for n in world.body_names():
        if all(f in n for f in frags):
            return world.body(n)
    raise KeyError(f"no body matching {frags}")

def _xy(b):
    return np.asarray(b.xy, dtype=float).reshape(-1)[:2]

def _holder(world):
    names = list(world.body_names())
    for frags in (("pod_holder_root",), ("pod_holder", "body"), ("pod_holder",), ("holder",)):
        for n in names:
            if all(f in n for f in frags):
                return world.body(n)
    raise KeyError(f"no holder body among {names}")
"""

CHECKPOINT_BLOCKS = {
    "perceive_scene": CP_HELPERS + """
sg = Subgraph(name="perceive_scene", skill="generic")

def holder_localized(world, outputs):
    h = _holder(world)
    c = outputs["holder_center"]
    return float(np.hypot(c["x"] - _xy(h)[0], c["y"] - _xy(h)[1])) < 0.002

def pod_localized(world, outputs):
    p = _body(world, "coffee_pod")
    t = outputs["pod_top"]
    return float(np.hypot(t["x"] - _xy(p)[0], t["y"] - _xy(p)[1])) < 0.0025

def perception_errors(world, outputs):
    h = _holder(world)
    p = _body(world, "coffee_pod")
    c, t = outputs["holder_center"], outputs["pod_top"]
    return {"holder_err_mm": [round((c["x"] - _xy(h)[0]) * 1000, 2), round((c["y"] - _xy(h)[1]) * 1000, 2)],
            "pod_err_mm": [round((t["x"] - _xy(p)[0]) * 1000, 2), round((t["y"] - _xy(p)[1]) * 1000, 2)],
            "yaw_deg": round(math.degrees(outputs["machine_yaw"]), 2)}

sg.add_checkpoint("holder_localized", holder_localized, diagnostics=perception_errors,
                  rationale="holder axis from the red rim fit is within 2 mm of the true holder", validate=True)
sg.add_checkpoint("pod_localized", pod_localized, diagnostics=perception_errors,
                  rationale="pod axis from the wall fit is within 2.5 mm of the true pod", validate=True)
""",
    "grasp_pod": CP_HELPERS + """
sg = Subgraph(name="grasp_pod", skill="generic")

def pod_held(world):
    return bool(_body(world, "coffee_pod").is_grasped())

def pod_state(world):
    p = _body(world, "coffee_pod")
    return {"pod_xyz": [round(float(v), 4) for v in (p.x, p.y, p.z)], "grasped": bool(p.is_grasped())}

sg.add_checkpoint("pod_held", pod_held, diagnostics=pod_state,
                  rationale="the jaws are in contact with the pod after closing", validate=True)
""",
    "insert_pod": CP_HELPERS + """
sg = Subgraph(name="insert_pod", skill="generic")

def pod_seated(world):
    p = _body(world, "coffee_pod")
    h = _holder(world)
    d = float(np.hypot(*(_xy(p) - _xy(h))))
    return d <= 0.0052 and float(p.z) - 0.0231 >= float(h.z) - 0.028

def seat_state(world):
    p = _body(world, "coffee_pod")
    h = _holder(world)
    return {"pod_minus_holder_mm": [round((float(a) - float(b)) * 1000, 1) for a, b in ((p.x, h.x), (p.y, h.y), (p.z, h.z))]}

sg.add_checkpoint("pod_seated", pod_seated, diagnostics=seat_state,
                  rationale="pod inside the holder on both axes (the success predicate's pod terms)", validate=True)
""",
    "close_lid": CP_HELPERS + """
sg = Subgraph(name="close_lid", skill="generic")

def lid_closed(world):
    return float(world.articulation("coffee_machine_lid_main_joint0").position) < 0.2618

def lid_state(world):
    return {"lid_qpos": round(float(world.articulation("coffee_machine_lid_main_joint0").position), 4)}

sg.add_checkpoint("lid_closed", lid_closed, diagnostics=lid_state,
                  rationale="lid hinge below 15 deg (the success predicate's lid term)", validate=True)
""",
}


def attach_checkpoints(sg: Subgraph) -> None:
    block = CHECKPOINT_BLOCKS.get(sg.name)
    if not block:
        return
    ns: dict = {"Subgraph": Subgraph, "Ref": Ref, "START": START, "END": END, "math": math, "np": np}
    exec(block, ns)
    for c in ns["sg"]._checkpoints:
        sg.add_checkpoint(c.name, c.predicate, diagnostics=c.diagnostics, rationale=c.rationale,
                          validate=c.validate, weight=c.weight)
    sg._set_source_block(block)
    sg.dump_checkpoints_module(HERE / "checkpoints" / f"{sg.name}.py")

# ---------------------------------------------------------------- top level
wf = Workflow(name="coffee_pod_and_lid",
              description="Vision-only: localize holder/lid/pod from RGB-D, grasp the pod, insert it, close the lid.")
for sg in (perceive, grasp, insert, lid):
    attach_checkpoints(sg)
    wf.add_subgraph(sg)
    wf.add_node(sg.name, type="subgraph", ref=sg.name)
wf.add_node("success", type="end", status="success")
wf.add_node("failure", type="end", status="failure")
wf.add_edge(START, "perceive_scene")
wf.add_conditional_edges("perceive_scene", {"found": "grasp_pod", "not_found": "failure"}, router_field="exit")
wf.add_conditional_edges("grasp_pod", {"grasped": "insert_pod", "failed": "failure"}, router_field="exit")
wf.add_conditional_edges("insert_pod", {"inserted": "close_lid", "failed": "failure"}, router_field="exit")
wf.add_conditional_edges("close_lid", {"closed": "success", "still_open": "failure", "failed": "failure"},
                         router_field="exit")
wf.save(HERE / "workflow.json")
print("saved", HERE / "workflow.json")
