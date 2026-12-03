# blocks_ranking_size: authoring report of the initial privileged code

A coding agent wrote this GaP graph (`workflow/`) with the privileged tool profile (read-only simulator tools allowed
where vision fails); the graph itself uses vision only. Development scenes are the author's own; the held-out scenes
were run once, on the frozen graph.

## Result

| scenes | successes | success rate | Wilson 95 % | target (>= 0.98) |
|---|---|---|---|---|
| development, unseen part (200 scenes, one complete run) | **198 / 200** | 0.990 | | met |
| held-out (500 scenes, run once) | **498 / 500** | **0.996** | [0.986, 0.999] | **met** |

- Tuning used only development scenes 0-199 and the author's own probes. Development scenes 200-399 were run exactly
  once, as the gate before the held-out run. The graph was unchanged before the gate, after it, and after the
  held-out run.
- Held-out frames per episode: p50 731, p90 752, p99 941 (limit 1200).
- Development episodes used: 709 of 3000.
- An earlier version of the graph (without the additions listed below) scored 200/200 on development scenes 0-199 and
  488/500 (97.6%) on a different set of 500 held-out scenes.

## What the graph does

The top level runs `perceive -> grasp_large -> place_large -> grasp_medium -> place_medium -> grasp_small -> place_small -> done`,
with these recovery routes: a second grasp attempt after `missed`/`failed` (`grasp_<r>_retry`), a grasp with the other
arm (`grasp_<r>_other_arm`), and one re-pick and re-place of a cube that `check_placed` sees off its slot
(`regrasp_<r>`, `replace_<r>`). Every other failure exit goes to `abort`. Retries are separate nodes that reuse the same
subgraph definition, so the graph has no cycles.

- **perceive_cubes** (`look` -> `plan`):
  - `find_cubes.py` is adapted from *perceiving-objects-by-height*. It lifts the head camera's metric depth to the
    world, keeps pixels 12-90 mm above the table, and splits them into blobs. Each blob is peeled so that a cube partly
    behind another still separates. Each top face gives the side length (its height above the table), the centre and
    the yaw (from a minimum-area rectangle). A top face cut off by the image edge or a nearer object is detected and
    its centre corrected.
  - The cubes are ranked by measured size. Colour is never used.
  - `plan_line.py` picks the row: y in front of every cube's start footprint (-0.18 to -0.20). It searches the row's
    centre x and the gap between faces (35 down to 10 mm) for an assignment in which each cube's carrier arm can both
    pick it and set it down accurately in its slot. The reach limits come from measurements: the left arm sets down
    accurately out to x = +0.10, and the right arm only to about x = -0.06.
- **grasp_<rank>** (`look -> locate -> hover -> look_close -> grasp -> relook -> check_held`):
  - `locate` matches blobs to the size measured at the start (within 4 mm), not by re-ranking. If the cube is hidden,
    it falls back to the remembered start position.
  - `hover` opens the gripper and pre-rotates it square to the cube's faces, above the cube. When the head camera saw
    the face cut off, the hover is moved so the wrist camera sees the whole face (the camera mount is read from an
    observation).
  - `look_close` re-measures the cube with that arm's wrist camera from about 0.2 m (accurate to about 0.5 mm). A close
    look that saw only a sliver of the face is rejected.
  - `grasp` re-centres, then descends vertically. It is closed-loop on the hand's own `get_tcp_pose`: it re-aims by
    the measured miss at the hover and at the bottom, and refuses to close if it ends more than 12 mm off. Then it
    closes and lifts, with lower or drawn-back lift poses as planner fallbacks. When the hand stops short, it tries the
    cube's other face pairs (yaw +90, then -90), then the fingers tipped 25° and 40° forward; it rejects arrivals more
    than 8 mm high, which would close on the cube's top edge. If every attempt fails, the other arm retries, after
    parking the idle arm with its jaws open.
  - `check_held` passes only if no blob of that size class is left anywhere on the table.
- **place_<rank>** (`place -> relook -> check_placed`):
  - The hand carries the cube at a safe height and sets it down with the jaws across the row (yaw ±90). (With the jaws
    along the row, every cube already in the row was shoved 1-3 cm along it when the next cube was released; across
    the row this drift is 0.1-0.3 mm.)
  - It descends with the same closed-loop re-aiming. A heading the planner refuses or that lands off falls back to the
    next heading. A raise before release goes to a second place attempt (`replace_<r>`). Nothing after the release
    raises.
  - It then releases, rises and sends the arm home.
  - `check_placed` takes a fresh head-camera look and requires a blob of the right size within 25 mm of the slot.
- **Every planned motion has fallbacks.** Each pose is retried, then near-identical variants are tried (+4/+8 mm
  higher, ±3/±6° yaw, ±3 mm aside). For short local moves, a plan much longer than the move needs (the planner
  flipping arm configuration) is skipped; such a swing can sweep a placed cube off the table.
- **Skills.** The registered grasp, transport and place bundles (*grasping-with-planner*, *grasping-direct-ik*,
  *transporting-objects*, *placing-on-support*, *pointing-wrist-cameras*) call tools this RoboTwin backend does not
  have: `curobo.*`, `robot.go_to_pose_cartesian`, `robot.execute_trajectory`, `motion.plan_joint`,
  `sim.get_entity_state`. Their contracts are kept as written, with the scripts in `workflow/scripts/move_cube/`
  written against `robot.go_to_pose` / `plan_to_pose` / `get_tcp_pose`: pre-rotate at the stand-off then a straight
  descent, look again up close before grasping, check arrival on the hand's own reading, and verify after release.
- **Checkpoints.** `workflow/checkpoints/<subgraph>.py` declares `validate=True` postconditions on privileged state,
  such as "<rank> cube lifted" and "<rank> cube in the row in order". `gap.execute` evaluates checkpoints only when the
  connector exposes `world_snapshot`; this RoboTwin connector does not, so `graph.checkpoints` is `null` in every
  trial. The per-trial `initial`/`final` privileged summaries of the rollout reports were used for diagnosis instead.

## Vision vs privileged state

No runtime node calls a `sim.*` tool. Perception uses the head RGB-D camera, plus wrist-camera RGB-D close looks from a
hover; the robot's own state is `get_tcp_pose`, `plan_to_pose` and the frame count. Vision never fell below the target,
so no part of the graph uses privileged state. A bring-up probe compared head-camera estimates with ground truth:
sides within 0.5 mm, centres within 2-4 mm.

## Remaining failure modes

- **Held-out (2 of 500):**
  - 8600153: the large cube sat far forward at (0.157, 0.044). The vertical hand stopped 35 mm short, and the
    next heading closed on the cube's edge and pushed it further out, to (0.088, 0.060). Neither arm's planner
    then reached a hover over it, so the other-arm retry aborted.
  - 8600291: all three cubes reached their slots, but grasp recoveries used up the time. The last placement ended at
    frame 1210, past the 1200-frame limit.
- **Development gate (2 of 200: 8500249, 8500383):** both ran out of frames. A cube landed 27 mm from its slot,
  just over the 25 mm tolerance of the graph's own placement check, although the arrangement would still have been
  valid. That triggered a full re-pick and re-place (~250 frames) and the episode hit the frame limit.
- **Not tried (the graph was frozen):**
  - a looser placement tolerance (the benchmark's check allows ±30 mm in y);
  - skipping a recovery when the frames left cannot cover it;
  - a drawn-in re-approach for cubes pushed out of reach.
