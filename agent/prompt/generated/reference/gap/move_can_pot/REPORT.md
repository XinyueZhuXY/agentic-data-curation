# move_can_pot: authoring report of the initial privileged code

A coding agent wrote this GaP graph (`workflow/`) with the privileged tool profile (read-only simulator tools allowed
where vision fails), building it from vision. Development scenes are the author's own; the held-out scenes were run
once, on the frozen graph.

## Result

| scenes | successes | success rate | Wilson 95 % | target (>= 0.98) |
|---|---|---|---|---|
| development (200 scenes, full set, one run) | **200 / 200** | 1.000 | [0.981, 1.000] | **met** |
| held-out (500 scenes, run once) | **500 / 500** | 1.000 | [0.992, 1.000] | **met** |

- Frames used: p50 / p90 / p99 = 143 / 145 / 148 (development) and 143 / 145 / 147 (held-out). The maximum was 150,
  against a limit of 400.
- No failures on either set. No joint reached its limit and the planner never refused a move in any counted run.
- Development episodes used: **293 / 3000**: 4 probe episodes, about 80 runs of 1-40 episodes while building and tuning
  the graph, and the one 200-episode run.
- The graph was not changed between the development run and the held-out run.

## The graph (`workflow/`)

```
START → perceive ─found→ grasp ─grasped→ place ─placed→ done (success)
          └not_found→ abort   └failed→ abort  └failed→ abort (failure)
```

1. **perceive** (`locate_can_pot.py`) works from cameras only.
   - Every metric-depth pixel from the head camera is lifted into the world frame using that camera's intrinsics and its
     camera-to-world pose.
   - Anything standing above the table (z = 0.74 m) counts as an object. The pot is the blob within 0.17 m of the table
     centre; its centre and half-width in x come from that blob's extent. The can is the blob beside the pot, and its
     side (x < 0 or x > 0) picks the arm.
   - The can is then measured again in the wrist camera on that side. At |x| ≈ 0.3 the can sits at the edge of the head
     camera's view; the cap is cut off and the estimate is pulled about 2 cm inward.
   - The can's axis is the midpoint of the 2–98 % extent of its top cap. The extent is used rather than the centroid
     because the near-side wall of the lid biases a centroid about 7 mm toward the camera.
   - Measured against the simulator's poses on development scenes, the can-axis error is p50 3.1 mm, p95 4.1 mm,
     max 4.4 mm.
2. **grasp**
   - `plan_side_grasp.py` builds the side grasp: the hand comes in from the robot's side with the jaws horizontal, and
     the gripper centre goes on the can axis at half the can's measured height. It produces one candidate per approach
     pitch, tried in order: 20°, 10°, 30°, 0°, 40°.
   - `approach_grasp.py` moves to a stand-off 8 cm back, then to the grasp. A planner refusal moves nothing, so the next
     pitch is tried.
   - Then the `robot.close_gripper` tool node, then `lift.py` raises the hand 5 cm.
   - On every scene the 20° pitch was the one used. A horizontal approach is often unreachable at can height.
3. **place**
   - `carry_place.py` carries the can at 5 cm height to 0.18 m beside the measured pot centre, on the can's own side, at
     the pot's measured y. It then lowers the can until its base is 6 mm above the table.
   - `release.py` opens the gripper and holds for 8 frames so the can settles.

Each subgraph exits through an `exit` field returned by its last script (`router_field: "exit"`); the top-level
conditional edges route on that field. (`workflow/scripts/probe/probe.py` is not referenced by `workflow.json` and never
runs.)

### Skills

- The registered skills assume `geometry.*`, `curobo.*` or `robot.go_to_pose_cartesian` tools, or LIBERO/Panda frames;
  RoboTwin exposes `robot.go_to_pose` with its own planner. So the scripts are new, but each one follows a skill's
  contract:
  - **perceive** follows the `perceiving-objects-by-height` method (depth in a height band above the support surface,
    grouped into blobs), specialised to an upright can.
  - **grasp** follows the `grasping-*` structure: approach, close, then a lift before transport.
  - **place** follows `transporting-objects` / `placing-on-support`: carry, descend, then open.
- The `skill` field is unset, because the validator (rule SK2) requires the canonical script when it is set.

### Checkpoints

- `workflow/checkpoints/{perceive,grasp,place}.py` define `validate=True` postconditions in the
  `CHECKPOINTS: list[Checkpoint]` form documented in `gap.runtime.verify.checkpoints`:
  - **perceive:** the camera estimate is within 12 mm of the can, and the arm matches the can's side.
  - **grasp:** the can is lifted and upright.
  - **place:** the can satisfies the task geometry, and the pot was not nudged.
- This RoboTwin runtime does not evaluate them (`graph.checkpoints` is `null` in every trial); they do not affect the
  episodes. The per-step simulator traces of the rollout reports were used for diagnosis instead.

## Vision vs privileged state

**No part of the graph uses privileged state.** No `sim.*` tool is called by any node of `workflow/`; every decision
comes from the four RGB-D cameras and the robot's own poses and frame count. Vision did not fail anywhere, so no
fallback to `sim.*` was needed. `sim.*` was used only for diagnosis: in temporary probe graphs (to learn the tool and
planner behaviour) and when reading the per-step simulator traces in the rollout reports.

## Remaining failure modes (none observed in a counted run)

- **Pot nudge.** With some pot models (z ≈ 0.809, rice-cooker shape with side plates) the inner finger can brush the
  pot during the last centimetres of the carry, moving it 3–6 mm. This happened in 1 of 200 development and 4 of 500
  held-out episodes, all of which still succeeded, because the check uses the pot's final pose. A placement closer than
  about 0.15 m made this a real failure early in development, which is why the distance is 0.18 m.
- **Margins.** The final |dy| reached 19 mm (the limit is 35 mm) and the final |dx| ranged from 0.172 to 0.188 (the
  limit is under 0.2). That is about 1 cm of margin on the far side in x.
- **Can tilting in the jaws.** With about 8 mm of grasp-centring error the can tilts in the jaws during the lift; the
  cap-extent centring keeps the error below that.
- **Planner behaviour.** Starting from home, RoboTwin's CuRobo planner sometimes refuses short moves or takes long
  swinging paths. The graph targets reachable pitched poses directly, with a fallback through the list of pitches.
