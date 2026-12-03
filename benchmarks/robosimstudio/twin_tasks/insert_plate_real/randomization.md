# Insert-plate / nominal_dr reset distribution

Task `insert_plate_real/nominal_dr`: pick up the cork plate from the box stack and stand it upright in the dish rack. Seed 0 is the nominal scene. It is materialized from the `nominal` values, with no camera jitter or image effects. Every nonzero seed independently draws the **realistic** profile around it. The cell (arms, cameras, mat, backdrop, lighting, image effects, camera calibration errors, arm start, arm joint errors, command path) is the same as in the other tasks of this cell; its groups and params are read from `tape_v3_real/core/randomization.yaml`. The object groups are in this task's `core/randomization.yaml`. Continuous object draws are uniform over the listed ranges; reset info logs all draws. Units are metres unless specified.

## Objects

| Object | Distribution |
| --- | --- |
| Plate | Free cork disc. Diameter 173.0–195.0 mm (nominal 184); thickness 8.5–11.5 mm (nominal 10); mass 40–60 g; friction 0.9. A small concentric ring mark (r 19 mm) on the top face, visual only. Lies flat on the top box: centre offset from the top box's centre in the top box frame dx −90…−72 mm (nominal −84.4), dy −15…+22 mm (nominal +4.5); yaw −90…90° (nominal 0°). Cork colour HSV h 0.075–0.095, s 0.44–0.56, v 0.69–0.79. |
| Box stack | Two white boxes standing on the mat, static (no joint). Bottom box 194.8–215.3 mm square (nominal 205) and 61.4–67.8 mm high (nominal 64.6); top box 194.8–215.3 mm square (nominal 205) and 76.4–84.4 mm high (nominal 80.4). Stack centre x 0.5001–0.5501 (nominal 0.5251), y −0.6533…−0.6033 (nominal −0.6283), yaw −6.9…9.1° (nominal 1.06°). Top box offset on the bottom box dx +1.4…+11.4 mm, dy −7.9…+2.1 mm, yaw −3.5…2.5°. White value 0.85–0.95; a teal side panel on the top box and a dark window on one face of the bottom box, both visual only. |
| Dish rack | Bamboo rack fixed to the world (no joint; its pose is drawn per episode). Two parallel rails 247.5–302.5 mm long (nominal 275), 15.3–20.7 mm wide (nominal 18), 12.75–17.25 mm high (nominal 15) standing on the mat, centre lines 96.6–113.4 mm apart (nominal 105), joined by two cross dowels at ±103.5–126.5 mm along the rails (nominal 115). Each rail carries 7 pegs at a 36–44 mm pitch (nominal 40), diameter 7.65–10.35 mm (nominal 9), 62.1–75.9 mm long above the rail (nominal 69); all pegs of an episode share one tilt along the rail, uniform ±5°; overall rack height 77–93 mm (nominal 85). Rack centre x 0.35–0.41 (nominal 0.380), y −0.325…−0.275 (nominal −0.300), yaw −38…−22° (nominal −30°); at yaw 0 the rails run along world x. Roll and pitch ±3° each, with the rack resting on the mat at its lowest corner. Colour HSV h 0.10–0.12, s 0.32–0.44, v 0.74–0.86. |

Shape draws change both visible and collision geometry; the success check uses the drawn geometry of the episode.

## Cell (shared)

- **Command path:** every command passes through
  - a per-arm joint speed cap of 3 rad/s, applied jointly to all joints;
  - a gripper rate limit of 5 strokes/s;
  - first-order actuator dynamics: 25 ms for the arm, 30 ms for the gripper.
- **Physics:** MuJoCo C library on the CPU, 20 Hz control with 25 substeps of 2 ms. The scene settles for 0.8 s before time zero.
- **Arm start:** both arms start at home plus a per-joint offset drawn uniformly in ±0.05 rad (joints 2 and 3: 0…+0.05 rad, never below their lower limit). Seed 0 starts exactly at home.
- **Joint limits:** the command range is 3° inside the hard limits (joint 2/3 lower stops exempt).
- **Appearance:** the mat is white foam tiles with a 1-inch blue grid in about 60 % of draws, otherwise other grid, wood, plain or cloth surfaces; the backdrop is a room photo; the YAM link2/link3 shells are white; moderate indoor lighting (key direction, intensity, ambient, colour temperature, 1–3 lights) varies per episode; nominal lights have no hard shadows.
- **Wide visual randomization:** about half of the nonzero seeds also get stronger lighting and image variation, visual-only clutter beyond the window and at the cell edges, occasional small visual-only distractors on the mat corners, mat stains, a tinted backdrop, a coloured label on the box stack or the rack, and camera motion blur. Everything added is visual only; physics is unchanged.
- **Camera jitter and calibration errors (per episode, nonzero seeds):** each camera's extrinsics (wrists about ±3 mm / ±1.5°, zed_left ±5 mm / ±0.5°), focal length ±1–2 %, principal point ±3–5 px and a small radial lens distortion; the right arm's base pose relative to the left (normal, sd 2 mm / 0.4°, bounded ±6 mm / ±1.2°); wider exposure and per-camera colour-gain spread. These are true per-episode camera variations: the reported intrinsics and camera poses are the ones used to render, depth is exact metric depth, and the lens distortion and image effects apply to the policy images only.
- **RGB effects:** mild brightness, contrast, saturation, hue, white balance, gamma and exposure changes, noise, blur, JPEG and vignette. Depth receives the camera jitter but no RGB effects.
- **Arm joint errors:** a per-episode joint calibration bias (the servo lands at the commanded angle plus the bias; uniform up to ±0.12° per joint, both arms) and a per-move spread of the controllers' landing error. Joint readings are the true joint angles; the bias offsets where the servo lands relative to the command.

Policy cameras are `zed_left` 640×360, `left_wrist` 640×400 and `right_wrist` 640×480. Each provides uint8 RGB, float32 metric depth (0 = no return), current intrinsics and the OpenCV world camera pose.

## Success

The plate stands in the rack:
- its disc plane within 35° of vertical, and its normal within 45° of the rail direction (the disc stands across the rails);
- its centre above the rack footprint, between the rails' outer faces;
- its lowest rim point within 30 mm of the rail tops;
- touching the rack, and not the box stack or a gripper;
- plate at rest (< 10 mm/s, < 0.1 rad/s).

Held for 0.5 s (`core/checker.py`).
