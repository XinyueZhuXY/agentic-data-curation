# turn_switch: authoring report of the initial privileged code

A coding agent wrote this GaP graph (`workflow/`) with the privileged tool profile (read-only simulator tools allowed
where vision fails); the graph itself uses vision only. Development scenes are the author's own; the held-out scenes
were run once, on the frozen graph.

## Result

| scenes | successes | success rate | Wilson 95 % | target (>= 0.98) |
| --- | --- | --- | --- | --- |
| development (200 scenes, full set) | **199 / 200** | **99.5 %** | [97.2 %, 99.9 %] | **met** |
| held-out (500 scenes, run once) | **493 / 500** | **98.6 %** | [97.1 %, 99.3 %] | **met** (point estimate; the interval reaches below 0.98) |

- Development episodes used: 308 of 3000.
- Frames per episode on the development run: median 119, p90 125, p99 247, max 256 (limit 400).

## What the graph does

```
START → perceive ──found──▶ press ──pressed──▶ verify ──flipped──▶ done
                                                  └─not_flipped─▶ press_again (deeper) ──▶ verify_again ──flipped──▶ done
        (not_found / failed / exhausted ──▶ fail)
```

1. **perceive** (`perceiving-switch-rocker`, generated): one look with the fixed head and front cameras
   (metric depth + calibrated poses). The switch is the only body above the table; its points are taken from every
   camera that sees it whole (the front camera is dropped when its image border cuts the switch, which happens near
   |x| ≈ 0.2 m). The face is the dominant vertical plane facing the robots (RANSAC over vertical planes, PCA refine);
   because the switch is turned at most 45°, the face normal is within 45° of −y, and when the best plane is >38° off a
   perpendicular plane is also tried and the one closer to −y wins (a deep housing's side wall can out-count its face
   near 45°). The rocker's **raised end** is what stands out of that face the most: the press point is the centroid of
   the top 45 % of the protrusion range. Output: press point, face normal, raised-end lean (up/right axis) and height.
2. **press** (`pressing-rocker-switch`, generated): closed gripper, fingers pitched 40° down (a level hand at the
   switch height is unreachable for most poses, measured with `robot.plan_to_pose`), fingertip modelled 0.15 m along
   the end pose's +x (measured from first contact). Stand-off 5 cm along the face normal, landing error corrected from
   the arm's own `get_ee_pose` (up to 3 iterations), then a straight press to 10 mm behind the press surface (the
   rocker hits its hard stop before that; the arm complies), back to the stand-off. Arm order: the arm on the switch's
   side (x + 0.25·n_x); the other arm takes over if the planner refuses or the first arm lands > 8 mm off (edge of
   its reach).
3. **verify** (`perceiving-switch-rocker`): `robot.go_home` on the pressing arm to clear the view, a fresh look,
   and the same perception. `flipped` when the raised end moved ≥ 5 mm to the other side (against its old lean) and
   stands ≥ 0.6 of its old height; otherwise a second, deeper press (14 mm) at the original press point and a last look.

## Vision vs privileged state

The graph uses **no privileged state**: every decision comes from the four calibrated RGB-D cameras (only head and
front are used) and the robot's own state (`robot.get_ee_pose`, `robot.plan_to_pose`, frame count). No `sim.*` tool is
called by any graph node. Privileged tools were used only for diagnosis while developing, in separate graphs that are
not part of `workflow/`: `sim.get_object_pose/obb` to check the estimated face normal against ground truth (within
~1°), and `sim.get_object_joints` read after each 2 mm press increment to measure where contact starts and how deep the
fingertip must go (this set `tip_m = 0.15` and the 10 mm press depth). `workflow/checkpoints/verify.py` declares a
`validate=True` checkpoint (rocker within 0.05 rad of its upper limit, from the privileged world); this RoboTwin
runtime does not evaluate it (`graph.checkpoints` is `null` in every trial).

## Remaining failure modes

- Development failure (1/200), scene 8500192: a small-toggle wall plate (≈4.5 mm proud). Both presses landed on the
  toggle's raised end (landing error ~2 mm) but the toggle did not go over; vision correctly reported `not_flipped`
  twice (raised end moved < 1 mm) and the graph ended at `fail`. Small toggles leave the least margin: the fingertip
  meets the plate when the toggle is nearly flush.
- Residual risks: a switch turned within ~1° of 45° (face vs side-wall choice), and the press point estimate for
  switches cut by the front camera's border (head camera only, ~2.5 mm/pixel).
- Held-out failures (7/500, scenes 8600008, 8600052, 8600199, 8600224, 8600262, 8600443, 8600487):
  - 5 are switches turned close to 45° (face normal 42-45° off −y): the face/side-wall choice is ambiguous there.
    In 8600224, 8600262 and 8600487 the press went into the wrong face (nothing moved; vision said `not_flipped`
    twice). In 8600008 and 8600199 the first look and the verify look disagreed on the face. Three of the five
    (8600199, 8600224, 8600487) were also at |x| ≈ 0.21-0.23 m, where the front camera is cut and only the head camera
    is used. This is the main remaining weakness.
  - 2 are small-toggle wall plates (≈4.5 mm proud), the same mode as development scene 8500192. In 8600052 the toggle
    never went over. In 8600443 vision saw it go over after the second press, but the joint stopped short of the
    0.05 rad success band.
  - Not tried: break the near-45° tie with a cue other than the normal angle, such as which plane the rocker ramp
    stands out of, or a close look with a wrist camera. For toggles, aim nearer the raised edge and add a third, deeper
    press.
