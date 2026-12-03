# click_bell: authoring report of the initial privileged code

A coding agent wrote this GaP graph (`workflow/`) with the privileged tool profile (read-only simulator tools allowed
where vision fails). Development scenes are the author's own; the held-out scenes were run once, on the frozen graph.

## Result

| scenes | successes | success rate | Wilson 95 % | target (>= 0.98) |
|---|---|---|---|---|
| development (200 scenes, full set) | **200 / 200** | 1.000 | [0.981, 1.000] | **met** |
| held-out (500 scenes, run once) | **500 / 500** | 1.000 | [0.992, 1.000] | **met** |

- The graph was not edited between the development run and the held-out run.
- Frames used per episode (limit 400): p50/p90/p99 = 89/92/98 (development), 90/92/99 (held-out). No planner failures,
  no joint at its limit.
- Development episodes used: 206 of 3000 (2 + 4 probes, 200 for the full set).

## The graph

```
START -> locate_bell [perceiving-objects-by-height]  found -> press_bell | not_found -> abort
         observe (robot.get_observation) -> perceive (perceive_by_height.py, head_camera) -> button (button_from_cloud.py)
press_bell [actuating-controls]  activated -> done | not_activated -> abort | failed -> abort
         press (actuate_until.py, adapted)
```

- **locate_bell** (vision only). The skill's canonical `perceive_by_height.py` (copied unchanged) fits the table plane in
  the head camera's metric depth and keeps pixels 8 mm-16 cm above it inside a 0.34 m disc around (0, -0.1) (keeps
  the arms out). The bell is the only blob. `button_from_cloud.py` takes the bell's top (98th percentile height) and the
  median xy of the points within 12 mm of it as the button, picks the arm on the bell's side (x < 0 -> left, else right),
  and returns an engagement end pose 8 cm (TCP) straight above the button, fingers pointing down.
- **press_bell**. `actuate_until.py`, adapted from actuating-controls' canonical script: this platform has neither
  `sim.evaluate_condition` nor a Cartesian move, so the gripper is closed, the arm planned to the engagement pose (with
  yaw / lower-height fallbacks if a plan fails; all 700 episodes used the first pose), then it steps down 1 cm at a
  time with `robot.go_to_pose`. The stop condition comes from the robot's own state, not the simulator: the gripper
  centre lagging its commanded position by > 4 mm means the closed fingers rest on the bell and push it. The sweep
  stopped after 4-6 steps in every episode; the benchmark's success check latches during that contact.

## Use of privileged state

None at runtime. The graph uses only the head camera's RGB-D and the robot's own TCP pose; no `sim.*` tool is called by
the frozen graph. The simulator's poses were used offline only, to measure perception error. Two checkpoint modules
(`workflow/checkpoints/*.py`, `validate=True`) compare the perceived button and the stopping TCP against the bell's true
pose; this RoboTwin runtime does not evaluate them (`graph.checkpoints = null` in every trial).

## Remaining failure modes (no failures observed)

- **Perception bias at the right table edge.** Button xy error vs the bell's origin: median 5.5 mm, p95 8.7 mm, but up
  to 21.6 mm (development) / 20.8 mm (held-out) for bells near x = +0.25, y < -0.16, where the bell is cut by the
  head-camera image edge and its blob is truncated (x extent ~4 cm instead of ~7 cm), pulling the estimate inward. The
  success tolerance is 2.5 cm, so these scenes have the least margin. They all succeeded, because the closed fingers
  have some width. Not tried (the graph was frozen once the development set passed): fusing the front camera or the
  right wrist camera, or fitting the circular top instead of averaging it.
- The fallback poses and the `not_activated` / `failed` -> abort routes were never exercised.
