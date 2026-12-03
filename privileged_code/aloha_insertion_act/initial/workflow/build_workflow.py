"""Build workflow.json and the checkpoint sidecars for the ALOHA peg-in-socket insertion (vision profile).

Run with the GAP interpreter:  <venv>/bin/python workflow/build_workflow.py
"""

import sys
from pathlib import Path

from gap.builder import END, START, Ref, Subgraph, Workflow

HERE = Path(__file__).resolve().parent

# ----------------------------------------------------------------------------- tunables
SETTLE_STEPS = 20
GRASP = dict(pitch_deg=60.0, peg_grasp_from_rear_m=0.045, socket_grasp_from_rear_m=0.03,
             peg_tcp_height_m=0.028, socket_tcp_height_m=0.032, standoff_m=0.06, lift_m=0.06)
EXECUTE = dict(hover_joint_speed=1.6, approach_speed_mps=0.15, lift_speed_mps=0.15, close_steps=25)
PRESENT = dict(mouth_point=[0.0, 0.5, 0.12], standoff_m=0.03, move_speed_mps=0.25)
ALIGN = dict(standoff_m=0.02, tolerance_m=0.0015, tolerance_deg=1.5, gain=0.9, rot_gain=0.9, max_rounds=4,
             move_speed_mps=0.08)
PUSH = dict(depth_m=0.035, standoff_m=0.02, speed_mps=0.08)


# ----------------------------------------------------------------------------- checkpoint sidecars
CHECKPOINTS = {
    "locate_parts": '''
sg = Subgraph(name="locate_parts", skill="perceiving-objects-by-height")

def _xy(w, name):
    b = w.body(name)
    return float(b.x), float(b.y)

def _perc_err(w, o, role):
    part = (o or {}).get(role) or {}
    c = part.get("center")
    if not c:
        return 1.0
    x, y = _xy(w, role)
    return math.hypot(c[0] - x, c[1] - y)

def _diag(w, o):
    out = {}
    for role in ("peg", "socket"):
        try:
            b = w.body(role)
            out[role + "_true_xy"] = [float(b.x), float(b.y), float(b.z)]
            out[role + "_err_mm"] = 1000.0 * _perc_err(w, o, role)
        except Exception as exc:
            out[role + "_error"] = str(exc)[:200]
    return out

sg.add_checkpoint(
    "parts_localized",
    lambda w, o: _perc_err(w, o, "peg") < 0.004 and _perc_err(w, o, "socket") < 0.004,
    diagnostics=_diag,
    rationale="the camera-measured peg and socket centres are within 4 mm of the true ones",
    validate=True,
)
''',
    "grasp_parts": '''
sg = Subgraph(name="grasp_parts", skill="picking-objects-by-axis")

def _diag(w, o):
    out = {}
    for role in ("peg", "socket"):
        try:
            b = w.body(role)
            out[role + "_pos"] = [float(b.x), float(b.y), float(b.z)]
        except Exception as exc:
            out[role + "_error"] = str(exc)[:200]
    return out

sg.add_checkpoint(
    "both_parts_lifted",
    lambda w, o: float(w.body("peg").z) > 0.04 and float(w.body("socket").z) > 0.05,
    diagnostics=_diag,
    rationale="after the lift both parts hang in their hands well above the table",
    validate=True,
)
''',
    "present_parts": '''
sg = Subgraph(name="present_parts", skill="planning-held-object-motion")

def _diag(w, o):
    out = {}
    for role in ("peg", "socket"):
        try:
            b = w.body(role)
            out[role + "_pos"] = [float(b.x), float(b.y), float(b.z)]
        except Exception as exc:
            out[role + "_error"] = str(exc)[:200]
    try:
        out["dy_mm"] = 1000.0 * (float(w.body("peg").y) - float(w.body("socket").y))
        out["dz_mm"] = 1000.0 * (float(w.body("peg").z) - float(w.body("socket").z))
    except Exception:
        pass
    return out

sg.add_checkpoint(
    "parts_coaxial_in_air",
    lambda w, o: (abs(float(w.body("peg").y) - float(w.body("socket").y)) < 0.008
                  and abs(float(w.body("peg").z) - float(w.body("socket").z)) < 0.008
                  and float(w.body("peg").z) > 0.05 and float(w.body("socket").z) > 0.05),
    diagnostics=_diag,
    rationale="the coarse approach leaves the peg within the socket's 8 mm clearance of its axis, both in the air",
    validate=True,
)
''',
}


def write_checkpoints() -> None:
    cp_dir = HERE / "checkpoints"
    cp_dir.mkdir(exist_ok=True)
    for name, block in CHECKPOINTS.items():
        sg = Subgraph(name=name, skill="generic")
        ns = {"Subgraph": Subgraph, "math": __import__("math"), "np": __import__("numpy")}
        exec(block, ns)  # noqa: S102 - our own literal builder block
        built = ns["sg"]
        built._set_source_block(block)
        built.dump_checkpoints_module(cp_dir / f"{name}.py")
        del sg


# ----------------------------------------------------------------------------- subgraphs
def locate_parts() -> Subgraph:
    sg = Subgraph(name="locate_parts", skill="perceiving-objects-by-height")
    sg.add_node("settle", type="tool", tool="robot.wait_steps", inputs={"steps": SETTLE_STEPS})
    sg.add_node("observe", type="tool", tool="robot.get_observation")
    sg.add_node("surface", type="script", script="scripts/locate_parts/perceive_support.py",
                inputs={"cameras": Ref("observe.cameras"), "camera_name": "top", "max_tilt_deg": 5.0,
                        "roi_center": [0.0, 0.55, 0.0], "roi_radius_m": 0.35})
    sg.add_node("find", type="script", script="scripts/locate_parts/perceive_by_height.py",
                inputs={"cameras": Ref("observe.cameras"), "camera_name": "top",
                        "plane_point": Ref("surface.plane_point"), "plane_normal": Ref("surface.plane_normal"),
                        "min_height_m": 0.006, "max_height_m": 0.09, "max_footprint_m": 0.3, "min_points": 30,
                        "roi_center": [0.0, 0.55, 0.0], "roi_radius_m": 0.40})
    sg.add_node("identify", type="script", script="scripts/locate_parts/identify_parts.py",
                inputs={"cameras": Ref("observe.cameras"), "candidates": Ref("find.candidates"),
                        "plane_point": Ref("surface.plane_point"), "plane_normal": Ref("surface.plane_normal"),
                        "fuse_cameras": ["top", "angle"]})
    sg.add_exit("found")
    sg.add_exit("not_found")
    sg.add_edge(START, "settle")
    sg.add_edge("settle", "observe")
    sg.add_edge("observe", "surface")
    sg.add_conditional_edges("surface", {"found": "find", "not_found": "not_found"}, router_field="route")
    sg.add_conditional_edges("find", {"found": "identify", "not_found": "not_found"}, router_field="route")
    sg.add_edge("identify", "found")
    sg.add_edge("found", END)
    sg.add_edge("not_found", END)
    sg.set_outputs(peg=Ref("identify.peg"), socket=Ref("identify.socket"), peg_arm=Ref("identify.peg_arm"),
                   socket_arm=Ref("identify.socket_arm"), table_z=Ref("identify.table_z"))
    sg.set_on_error("not_found_error")
    return sg


def grasp_parts() -> Subgraph:
    sg = Subgraph(name="grasp_parts", skill="picking-objects-by-axis")
    for name, t in (("peg", "SceneEntity"), ("socket", "SceneEntity"), ("peg_arm", "int"), ("socket_arm", "int"),
                    ("table_z", "float")):
        sg.add_input(name, type_name=t)
    sg.add_node("plan", type="script", script="scripts/grasp_parts/build_grasp.py",
                inputs={"peg": Ref("in.peg"), "socket": Ref("in.socket"), "peg_arm": Ref("in.peg_arm"),
                        "socket_arm": Ref("in.socket_arm"), "table_z": Ref("in.table_z"), **GRASP})
    sg.add_node("grasp", type="script", script="scripts/grasp_parts/execute_grasp.py",
                inputs={"peg_plan": Ref("plan.peg_plan"), "socket_plan": Ref("plan.socket_plan"), **EXECUTE})
    sg.add_exit("grasped")
    sg.add_exit("missed")
    sg.add_edge(START, "plan")
    sg.add_edge("plan", "grasp")
    sg.add_conditional_edges("grasp", {"grasped": "grasped", "missed": "missed"}, router_field="route")
    sg.add_edge("grasped", END)
    sg.add_edge("missed", END)
    sg.set_outputs(peg_grasp=Ref("grasp.peg_grasp"), socket_grasp=Ref("grasp.socket_grasp"),
                   command=Ref("grasp.command"))
    sg.set_on_error("unreachable")
    return sg


def present_parts() -> Subgraph:
    sg = Subgraph(name="present_parts", skill="planning-held-object-motion")
    sg.add_input("peg_grasp", type_name="AttachedObject")
    sg.add_input("socket_grasp", type_name="AttachedObject")
    sg.add_input("command", type_name="JointState")
    sg.add_node("carry", type="script", script="scripts/present_parts/plan_clearance_motion.py",
                inputs={"peg_grasp": Ref("in.peg_grasp"), "socket_grasp": Ref("in.socket_grasp"),
                        "command": Ref("in.command"), **PRESENT})
    sg.add_exit("presented")
    sg.add_edge(START, "carry")
    sg.add_edge("carry", "presented")
    sg.add_edge("presented", END)
    sg.set_outputs(peg_hold=Ref("carry.peg_hold"), socket_hold=Ref("carry.socket_hold"),
                   command=Ref("carry.command"))
    sg.set_on_error("blocked")
    return sg


def align_insert() -> Subgraph:
    """look/correct until aligned, push; if the push did not finish the task, back out and try once more."""
    sg = Subgraph(name="align_insert", skill="aligning-held-tool-to-hole")
    sg.add_input("peg_hold", type_name="AttachedObject")
    sg.add_input("socket_hold", type_name="AttachedObject")
    sg.add_input("command", type_name="JointState")
    holds = {"peg_hold": Ref("in.peg_hold"), "socket_hold": Ref("in.socket_hold")}
    previous = {1: Ref("in.command"), 2: Ref("retreat_1.command")}
    for k in (1, 2):
        sg.add_node(f"align_{k}", type="script", script="scripts/align_and_insert/align_tool_to_hole.py",
                    inputs={**holds, "command": previous[k], **ALIGN})
        sg.add_node(f"push_{k}", type="script", script="scripts/align_and_insert/push_peg.py",
                    inputs={"peg_hold": Ref("in.peg_hold"), "hole_world": Ref(f"align_{k}.hole_world"),
                            "hole_axis_world": Ref(f"align_{k}.hole_axis_world"),
                            "tip_in_tcp": Ref(f"align_{k}.tip_in_tcp"), "command": Ref(f"align_{k}.command"),
                            **PUSH})
    sg.add_node("retreat_1", type="script", script="scripts/align_and_insert/push_peg.py",
                inputs={"peg_hold": Ref("in.peg_hold"), "hole_world": Ref("align_1.hole_world"),
                        "hole_axis_world": Ref("align_1.hole_axis_world"), "tip_in_tcp": Ref("align_1.tip_in_tcp"),
                        "command": Ref("push_1.command"), "retreat": True,
                        **{k: v for k, v in PUSH.items() if k != "depth_m"}})
    sg.add_exit("pushed")
    sg.add_edge(START, "align_1")
    sg.add_conditional_edges("align_1", {"aligned": "push_1", "not_aligned": "push_1"}, router_field="route")
    sg.add_conditional_edges("push_1", {"pushed": "retreat_1", "blocked": "retreat_1"}, router_field="route")
    sg.add_edge("retreat_1", "align_2")
    # second try: push even when the looks did not fully converge (stopping short cannot succeed)
    sg.add_conditional_edges("align_2", {"aligned": "push_2", "not_aligned": "push_2"}, router_field="route")
    sg.add_conditional_edges("push_2", {"pushed": "pushed", "blocked": "pushed"}, router_field="route")
    sg.add_edge("pushed", END)
    sg.set_outputs(depth_mm=Ref("push_2.depth_mm"))
    sg.set_on_error("not_aligned_error")
    return sg


def build(out_dir: Path) -> None:
    wf = Workflow(name="aloha_insertion_vision", description=(
        "Vision-only bimanual peg-in-socket: locate both parts by height above the fitted table, pick each "
        "from its rear end with the nearer arm, carry them coaxial in the air, align the peg to the socket "
        "mouth by looking with the fixed cameras, push."))
    for sg in (locate_parts(), grasp_parts(), present_parts(), align_insert()):
        wf.add_subgraph(sg)
        wf.add_node(sg.name, type="subgraph", ref=sg.name)
    wf.add_node("done", type="end", status="success")
    wf.add_node("failed", type="end", status="failure")
    wf.add_edge(START, "locate_parts")
    wf.add_conditional_edges("locate_parts", {"found": "grasp_parts", "not_found": "failed",
                                              "not_found_error": "failed"}, router_field="exit")
    wf.add_conditional_edges("grasp_parts", {"grasped": "present_parts", "missed": "failed",
                                             "unreachable": "failed"}, router_field="exit")
    wf.add_conditional_edges("present_parts", {"presented": "align_insert", "blocked": "failed"},
                             router_field="exit")
    wf.add_conditional_edges("align_insert", {"pushed": "done", "not_aligned_error": "failed"}, router_field="exit")
    wf.save(out_dir / "workflow.json")


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE
    build(out)
    write_checkpoints()
    print("wrote", out / "workflow.json")
