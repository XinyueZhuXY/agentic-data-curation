"""Author workflow/ for robomimic Square (NutAssemblySquare) with the GAP builder.

Top level (each box is a subgraph instance; retries are unrolled, so the graph
is a DAG and every retry has a fixed budget):

  locate_nut -> grasp_handle -> carry_to_peg -> thread_on_peg -> release_nut -> success
                     |               |               |               |
                  missed          dropped       blocked (held)     off_peg
                     v               v               v               v
               grasp_handle_2  grasp_handle_2   carry_to_peg_2   grasp_handle_2
  grasp_handle_2 -> carry_to_peg_2 -> thread_on_peg_2 -> release_nut_2 -> success
  (the second attempt chain; any miss there -> failure)

The installed GAP schema has no `max_visits` node field, so bounded retry is
expressed by re-instancing the same subgraph definition (and, inside a
subgraph, repeating the measure/move pair a fixed number of times).

Task constants (from the measured briefing; fixed across resets):
  * peg1 world (0.23, 0.10, 0.85), half-height 0.10; robot0_base at world
    (-0.56, 0, 0.912) with identity rotation -> in the connector (robot-base)
    frame the peg axis is at (0.79, 0.10) and its top at z = 0.038.
    sim.* tools do not resolve peg1, so it enters the graph as a literal.
  * table top z = -0.092 (base frame); a resting nut's centre is at -0.082.
  * the nut body origin is the ring centre (the hole); the handle bar is along
    the nut's local +x.
"""

import inspect
import shutil
import sys
from pathlib import Path

from gap.builder import END, START, Ref, Subgraph, Workflow

sys.path.insert(0, str(Path(__file__).resolve().parent))
import checkpoints_def as ck  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
WF = ROOT / "workflow"
SRC = ROOT / "build" / "scripts"

NUT = "SquareNut"
PEG_XY = [0.79, 0.10]
PEG_TOP_Z = 0.038
CARRY_NUT_Z = PEG_TOP_Z + 0.032   # nut centre; its underside clears the peg top by ~2 cm
RELEASE_NUT_Z = -0.060            # ~2 cm above resting, fingertips still clear of the table
TABLE_NUT_Z = -0.082
PEG_AZIMUTH_DEG = 7.8             # hand azimuth about the base when it holds the nut over the peg
MATE_ROUNDS = 3                   # measure/move rounds of the carry mate
MATE_TOL_M = 0.0025
SERVO_TOL_M = 0.001               # go_to_pose's own default arrival tolerance is ~3-5 mm


# --------------------------------------------------------------------------- locate
locate = Subgraph(name="locate_nut", skill="perceiving-objects-oneshot")
locate.add_node("locate", type="tool", tool="sim.get_object_obb", inputs={"object_name": NUT})
locate.add_exit("found")
locate.add_edge(START, "locate")
locate.add_edge("locate", "found")
locate.add_edge("found", END)
locate.set_outputs(nut_obb=Ref("locate.obb"))
locate.set_on_error("not_found")

# --------------------------------------------------------------------------- grasp
grasp = Subgraph(name="grasp_handle", skill="grasping-direct-ik")
grasp.add_input("nut_obb", type_name="OrientedBoundingBox")
grasp.add_node("open", type="tool", tool="robot.open_gripper", inputs={"settle_steps": 4})
GRASP_IN = {"target_obb": Ref("in.nut_obb"), "object_name": NUT, "handle_offset": 0.060,
            "tcp_above_grip": 0.107, "grasp_dz": 0.004, "close_axis_tcp": [1.0, 0.0, 0.0],
            "rest_z_min": TABLE_NUT_Z, "peg_azimuth_deg": PEG_AZIMUTH_DEG}
grasp.add_node("plan_grasp", type="script", script="scripts/grasp_handle/compute_handle_grasp.py",
               inputs=GRASP_IN)
grasp.add_node("pre_rotate_a", type="script", script="scripts/grasp_handle/move_hand.py",
               inputs={"pose": Ref("plan_grasp.turn_half_pose")})
grasp.add_node("pre_rotate_b", type="script", script="scripts/grasp_handle/move_hand.py",
               inputs={"pose": Ref("plan_grasp.turn_pose")})
grasp.add_node("compute_grasp", type="script", script="scripts/grasp_handle/compute_handle_grasp.py",
               inputs={**GRASP_IN, "heading_deg": Ref("plan_grasp.heading_deg")})
grasp.add_node("compute_align", type="script", script="scripts/grasp_handle/compute_align_pose.py",
               inputs={"grasp_pose": Ref("compute_grasp.grasp_pose"), "target_obb": Ref("in.nut_obb"),
                       "clearance": 0.08})
grasp.add_node("rotate_align", type="script", script="scripts/grasp_handle/move_hand.py",
               inputs={"pose": Ref("compute_align.align_pose")})
grasp.add_node("descend", type="script", script="scripts/grasp_handle/move_hand.py",
               inputs={"pose": Ref("compute_grasp.grasp_pose")})
grasp.add_node("close", type="tool", tool="robot.close_gripper", inputs={"settle_steps": 10})
grasp.add_node("check_grasp", type="script", script="scripts/grasp_handle/check_grasp.py",
               inputs={"object_name": NUT})
grasp.add_exit("grasped")
grasp.add_exit("missed")
for a, b in [(START, "open"), ("open", "plan_grasp"), ("plan_grasp", "pre_rotate_a"),
             ("pre_rotate_a", "pre_rotate_b"), ("pre_rotate_b", "compute_grasp"),
             ("compute_grasp", "compute_align"),
             ("compute_align", "rotate_align"), ("rotate_align", "descend"), ("descend", "close"),
             ("close", "check_grasp")]:
    grasp.add_edge(a, b)
grasp.add_conditional_edges("check_grasp", {"held": "grasped", "missed": "missed"}, router_field="route")
grasp.add_edge("grasped", END)
grasp.add_edge("missed", END)
grasp.set_on_error("failed")
grasp.add_checkpoint("target_held", ck.target_held, diagnostics=ck.held_diag,
                     rationale="after close the nut touches the gripper and the jaws are not shut",
                     validate=True)

# --------------------------------------------------------------------------- carry
carry = Subgraph(name="carry_to_peg", skill="placing-held-feature")
carry.add_node("lift_plan", type="script", script="scripts/carry_to_peg/lift_pose.py",
               inputs={"nut_target_z": CARRY_NUT_Z, "object_name": NUT})
carry.add_node("lift", type="script", script="scripts/carry_to_peg/move_hand.py",
               inputs={"pose": Ref("lift_plan.pose")})
SQUARE_IN = {"object_name": NUT, "tol_deg": 2.0, "min_nut_z": TABLE_NUT_Z + 0.03,
             "peg_azimuth_deg": PEG_AZIMUTH_DEG}
carry.add_node("square_1", type="script", script="scripts/carry_to_peg/square_to_peg.py", inputs=SQUARE_IN)
carry.add_node("turn_a", type="script", script="scripts/carry_to_peg/move_hand.py",
               inputs={"pose": Ref("square_1.pose_half")})
carry.add_node("turn_b", type="script", script="scripts/carry_to_peg/move_hand.py",
               inputs={"pose": Ref("square_1.pose")})
carry.add_node("square_2", type="script", script="scripts/carry_to_peg/square_to_peg.py", inputs=SQUARE_IN)
carry.add_node("turn_c", type="script", script="scripts/carry_to_peg/move_hand.py",
               inputs={"pose": Ref("square_2.pose")})
carry.add_exit("aligned")
carry.add_exit("dropped")
carry.add_exit("unaligned")
carry.add_edge(START, "lift_plan")
carry.add_edge("lift_plan", "lift")
carry.add_edge("lift", "square_1")
carry.add_conditional_edges("square_1", {"turn": "turn_a", "square": "mate_1", "dropped": "dropped"},
                            router_field="route")
carry.add_edge("turn_a", "turn_b")
carry.add_edge("turn_b", "square_2")
carry.add_conditional_edges("square_2", {"turn": "turn_c", "square": "mate_1", "dropped": "dropped"},
                            router_field="route")
carry.add_edge("turn_c", "mate_1")
for i in range(1, MATE_ROUNDS + 1):
    carry.add_node(f"mate_{i}", type="script", script="scripts/carry_to_peg/mate_feature.py",
                   inputs={"target": [PEG_XY[0], PEG_XY[1], CARRY_NUT_Z], "object_name": NUT,
                           "feature_local": [0.0, 0.0, 0.0]})
    carry.add_node(f"gate_{i}", type="script", script="scripts/carry_to_peg/mate_gate.py",
                   inputs={"distance_m": Ref(f"mate_{i}.distance_m"), "move_m": Ref(f"mate_{i}.move_m"),
                           "tol_m": MATE_TOL_M})
    carry.add_edge(f"mate_{i}", f"gate_{i}")
    if i < MATE_ROUNDS:
        carry.add_node(f"move_{i}", type="script", script="scripts/carry_to_peg/move_hand.py",
                       inputs={"pose": Ref(f"mate_{i}.hand_goal"), "tolerance": SERVO_TOL_M})
        carry.add_conditional_edges(f"gate_{i}", {"aligned": "aligned", "move": f"move_{i}"},
                                    router_field="route")
        carry.add_edge(f"move_{i}", f"mate_{i + 1}")
    else:
        carry.add_conditional_edges(f"gate_{i}", {"aligned": "aligned", "move": "unaligned"},
                                    router_field="route")
carry.add_edge("aligned", END)
carry.add_edge("dropped", END)
carry.add_edge("unaligned", END)
carry.set_on_error("blocked")
carry.add_checkpoint("nut_over_peg", ck.nut_over_peg, diagnostics=ck.nut_peg_diag,
                     rationale="the held nut's hole is over the peg axis, above the peg top",
                     validate=True)

# --------------------------------------------------------------------------- thread onto the peg
thread = Subgraph(name="thread_on_peg", skill="placing-held-feature")
thread.add_node("plan_descent", type="script", script="scripts/thread_on_peg/mate_feature.py",
                inputs={"target": [PEG_XY[0], PEG_XY[1], RELEASE_NUT_Z], "object_name": NUT,
                        "feature_local": [0.0, 0.0, 0.0]})
thread.add_node("descend", type="script", script="scripts/thread_on_peg/move_hand.py",
                inputs={"pose": Ref("plan_descent.hand_goal"), "cartesian": True})
thread.add_node("check_seated", type="script", script="scripts/thread_on_peg/check_seated.py",
                inputs={"peg_xy": PEG_XY, "peg_top_z": PEG_TOP_Z, "object_name": NUT})
thread.add_exit("seated")
thread.add_exit("blocked")
thread.add_edge(START, "plan_descent")
thread.add_edge("plan_descent", "descend")
thread.add_edge("descend", "check_seated")
thread.add_conditional_edges("check_seated", {"seated": "seated", "blocked": "blocked"},
                             router_field="route")
thread.add_edge("seated", END)
thread.add_edge("blocked", END)
thread.set_on_error("failed")
thread.add_checkpoint("nut_around_peg", ck.nut_around_peg, diagnostics=ck.nut_peg_diag,
                      rationale="the ring is below the peg top and centred on the peg",
                      validate=True)

# --------------------------------------------------------------------------- release
rel = Subgraph(name="release_nut", skill="executing-feature-mating")
rel.add_node("read_pose", type="tool", tool="robot.get_ee_pose", inputs={})
rel.add_node("release", type="script", script="scripts/release_nut/release_and_retract.py",
             inputs={"final_pose": Ref("read_pose.pose"), "retract_m": 0.08,
                     "open_settle_steps": 6, "settle_steps": 3})
rel.add_node("verify_1", type="script", script="scripts/release_nut/verify_success.py",
             inputs={"peg_xy": PEG_XY, "object_name": NUT})
rel.add_node("settle", type="script", script="scripts/release_nut/wait_settle.py", inputs={"steps": 10})
rel.add_node("verify_2", type="script", script="scripts/release_nut/verify_success.py",
             inputs={"peg_xy": PEG_XY, "object_name": NUT})
rel.add_exit("released")
rel.add_exit("off_peg")
rel.add_exit("stuck")
rel.add_edge(START, "read_pose")
rel.add_edge("read_pose", "release")
rel.add_edge("release", "verify_1")
rel.add_conditional_edges("verify_1", {"success": "released", "settling": "settle", "off_peg": "off_peg"},
                          router_field="route")
rel.add_edge("settle", "verify_2")
rel.add_conditional_edges("verify_2", {"success": "released", "settling": "stuck", "off_peg": "off_peg"},
                          router_field="route")
rel.add_edge("released", END)
rel.add_edge("off_peg", END)
rel.add_edge("stuck", END)
rel.set_on_error("blocked")
rel.add_checkpoint("native_success", ck.native_success, diagnostics=ck.nut_peg_diag,
                   rationale="robomimic Square success: nut on peg1 below 0.870 m world and released",
                   validate=True)

# --------------------------------------------------------------------------- workflow
SUBGRAPHS = (locate, grasp, carry, thread, rel)
wf = Workflow(name="robomimic_square_nut_on_peg",
              description="Grasp the square nut by its handle, square it to peg1, thread it down, release.")
for sg in SUBGRAPHS:
    wf.add_subgraph(sg)
GRASP_IN = {"nut_obb": Ref("locate_nut.nut_obb")}
wf.add_node("locate_nut", type="subgraph", ref="locate_nut")
wf.add_node("success", type="end", status="success")
wf.add_node("failure", type="end", status="failure")
wf.add_edge(START, "locate_nut")
wf.add_conditional_edges("locate_nut", {"found": "grasp_handle", "not_found": "failure"}, router_field="exit")


def chain(sfx: str, retry: str, retry_held: str) -> None:
    """One grasp -> carry -> thread -> release attempt.

    Misses with the nut out of hand go to `retry` (re-grasp); a descent blocked
    with the nut still held goes to `retry_held` (re-lift and re-mate).
    """
    g, c, t, r = (f"{n}{sfx}" for n in ("grasp_handle", "carry_to_peg", "thread_on_peg", "release_nut"))
    wf.add_node(g, type="subgraph", ref="grasp_handle")
    wf.add_node(c, type="subgraph", ref="carry_to_peg")
    wf.add_node(t, type="subgraph", ref="thread_on_peg")
    wf.add_node(r, type="subgraph", ref="release_nut")
    wf.add_conditional_edges(g, {"grasped": c, "missed": retry, "failed": "failure"}, router_field="exit")
    wf.add_conditional_edges(c, {"aligned": t, "unaligned": t, "dropped": retry, "blocked": "failure"}, router_field="exit")
    wf.add_conditional_edges(t, {"seated": r, "blocked": retry_held, "failed": "failure"}, router_field="exit")
    wf.add_conditional_edges(r, {"released": "success", "off_peg": retry, "stuck": "failure",
                                 "blocked": "failure"}, router_field="exit")


chain("", "grasp_handle_2", "carry_to_peg_2")
chain("_2", "failure", "failure")

if WF.exists():
    shutil.rmtree(WF)
WF.mkdir(parents=True)
shutil.copytree(SRC, WF / "scripts")
wf.save(WF / "workflow.json")

# Checkpoint sidecars re-exec a builder block: the predicate sources plus an `sg`
# carrying the same add_checkpoint calls.
for sg in SUBGRAPHS:
    if not sg._checkpoints:
        continue
    fns = []
    for c in sg._checkpoints:
        for fn in (c.predicate, c.diagnostics):
            if fn is not None and fn not in fns:
                fns.append(fn)
    block = "\n\n".join(inspect.getsource(fn) for fn in fns)
    block += f"\n\nsg = Subgraph(name={sg.name!r}, skill={sg._skill!r})\n"
    for c in sg._checkpoints:
        diag = c.diagnostics.__name__ if c.diagnostics is not None else "None"
        block += (f"sg.add_checkpoint({c.name!r}, {c.predicate.__name__}, diagnostics={diag}, "
                  f"rationale={c.rationale!r}, validate={c.validate!r})\n")
    sg._set_source_block(block)
    sg.dump_checkpoints_module(WF / "checkpoints" / f"{sg.name}.py")
print("saved", WF)
