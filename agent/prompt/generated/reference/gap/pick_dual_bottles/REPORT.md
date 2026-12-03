# pick_dual_bottles: authoring report of the initial privileged code

A coding agent wrote this GaP graph (`workflow/`) with the vision tool profile (cameras and the robot's own state; no
simulator tools). Development scenes are the author's own; the held-out scenes were run once, on the frozen graph.

## Result

| scenes | successes | success rate | Wilson 95 % | target (>= 0.98) |
| --- | --- | --- | --- | --- |
| development (200 scenes, horizon 400) | **199 / 200** | **0.995** | [0.972, 0.999] | **met** |
| held-out (500 scenes, run once) | **496 / 500** | **0.992** | [0.980, 0.997] | **met** |

- Development episodes used: 237 of 1500: probes, 2- and 20-episode checks, and one full 200-episode run.
- Frames per episode: p50 / p90 / p99 = 113 / 117 / 120 (development), 113 / 117 / 121 (held-out), of the 400 allowed.
- The development run met the target on its first complete run; the graph was frozen at that point and not tuned
  further.
- The graph is built with the GAP builder (`gap.builder.Subgraph` / `Workflow`).

## The graph

```
START → perceive_bottles ─found→ grasp_bottles ─grasped→ lift_and_carry ─holding→ success
              │ not_found / failed        │ failed               │ failed
              └──────────────→ failure ←──┴──────────────────────┘
```

1. **`perceive_bottles`** (generated skill `perceiving-standing-bottles`; it specialises
   `perceiving-objects-by-height` for two upright cylinders).
   - `observe` (`robot.get_observation`) → `locate` (script).
   - Depth from head_camera and front_camera is lifted to the world. Points 1.2-32 cm above the table (z = 0.74) inside
     the table region are kept, then binned on a 1 cm XY grid. The two largest connected footprints are the bottles;
     the one with the smaller x is the left bottle.
   - A camera sees only the near half of a cylinder, so the axis comes from a least-squares circle fit to the body
     slice (2-10 cm up) of both cameras' points, not from the centroid.
   - Routes `found` / `not_found`. Output: one upright OBB per bottle.
   - Axis error against the simulator's bottle poses was about 1-2 mm in the inspected episodes.
2. **`grasp_bottles`** (generated skill `grasping-bottles-side`).
   - `plan` → `pregrasp` → `approach` → `close`. All three motions are single `robot.move_arms` tool nodes that move
     both arms together.
   - `plan` puts each hand level, pointing from the arm's shoulder toward its bottle. The TCP goes 1 cm short of the
     measured axis, 15 cm above the table, so the jaws close across the 6.4-6.8 cm body. The stand-off is 11 cm back
     along the approach.
   - Each stand-off and grasp pose is checked with `robot.plan_to_pose`, which moves nothing. The ladder tries level
     first (heights 0.15 / 0.13 / 0.165 / 0.11 m), then pitches of 10 / 20 / 30°, and two headings each.
3. **`lift_and_carry`** (generated skill `carrying-held-bottles`; it is `transporting-objects` without the release).
   - `lift`: TCP up 10 cm.
   - `carry`: bottle axes to (∓0.085, -0.10) and 15 cm above the grasp height, keeping the grasp rotation. The bottle
     base ends near z = 0.89, so the reference point is about 1.01 > 0.89.

No `sim.*` tool is used. The graph uses only camera data and the robot's own pose readings.

### Measured facts behind the design (from probe episodes run through graph nodes)

- **Jaw axis.** The aloha jaws open along the end frame's **y** axis, which is horizontal at the home rotation.
  Wrist-camera depth puts a fingertip at ee y = +0.045 m, x = 0.133-0.156 m.
- **Rolling the hand.** A quarter roll, which makes the jaws vertical, pushed the bottles about 3.7 cm and tipped them
  about 30° on the approach.
- **Pitching the hand.** A hand pitched 30° down can reach low on the bottle, but its housing hits the bottle's upper
  half, tips it, and the bottle is lost on close or lift.
- **Level and high.** A level hand low on the bottle (8-11 cm up) cannot be reached for most scenes, but a level hand
  at 14-15 cm can, and it does not disturb the bottle.

## Remaining failure modes

- **Stand-off refused by the planner** (the one development failure and all 4 held-out failures:
  `grasp_bottles.pregrasp` ended with `robot.move_arms: RoboTwin's planner found no path to the target (nothing
  moved)`).
  - `robot.plan_to_pose` had reported that stand-off as reachable a moment earlier. The CuRobo planner is not
    deterministic from run to run, so a pose that passes the check can still be refused on execution.
  - The graph has no retry here, so the episode fails.
  - Not tried (the graph was frozen once the development run passed): a bounded conditional retry on `pregrasp` that
    tries the next ladder candidate.
- **Checkpoints.** The three `validate=True` checkpoints load with `gap.runtime.verify.load_checkpoints`; this runtime
  does not evaluate them (every trial reports `graph.checkpoints = null`). Diagnosis used each node's `boundary` (the
  privileged state as each node exits) in the rollout reports instead.
- **Camera refresh.** The SAPIEN log warns "getting picture without taking picture since last camera update". The
  graph perceives only once, on the static scene before any motion, so it is not affected. A graph that looks again
  mid-task should take this into account.
