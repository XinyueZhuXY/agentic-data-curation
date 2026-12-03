# Tape / nominal_dr reset distribution

Seed 0 is the inherited key-box nominal physical cell with the ZED 2 left / ZED X Mini left / D405 calibration. Every nonzero seed independently draws the **realistic** profile below. Units are metres unless specified. Bounded normal distributions, muted lab/home materials; no neon or psychedelic backgrounds. Full numeric distributions and per-camera response centres are in `core/randomization.yaml`; reset info logs all draws.

| Group | Main ranges |
| --- | --- |
| Tape ring | OD 88–100 mm, centre 93; ID 72–78 mm, centre 73.6; height 22–26 mm, centre 24; mass 47–64 g, centre 55. Flat on the mat. XY x=.300–.395, y=−.180…−.040; yaw −180…180°. Blue 95%, rare beige/black/green; cardboard core tones. |
| Box | 245–255 × 146–160 × 151–160 mm, centred on person measurement 250 × 150 × 155; housing and two passive drawers total .64–.76 kg, centred .70. Small split, wall/front thickness and finger-notch differences. |
| Drawer start / resistance | Top starts 120–165 mm open (normal centre 150 mm, σ=12 mm), bottom closed; dry runner friction .28–.45 N, damping .8–1.2 N s/m. Actual slide joints, no drawer motor. |
| Box pose | Relative to nominal: x +1…+61 mm (mean +31, σ=15 mm), y ±30 mm (σ=15 mm), yaw ±10° (σ=5°). This centres nonzero variants on the recorded box pose; the inherited invisible rear collider moves back at least 60 mm, and farther only if the drawn footprint needs it, to retain 12 mm conservative clearance. |
| Arm start | Home plus N(0,.025²) rad, bounded ±.05; source joints 2/3 additionally condition on their lower limit 0. Both arms are initialized and settled while holding these targets, before time zero. Seed 0 stays exact nominal. |
| Background / light | Cream/grey/blue/dark grid mats, wood, neutral paint/plain surfaces, rare muted cloth; source room/slats/glass-like walls. Moderate indoor key direction, intensity, ambient, temperature and 1–3 lights. Robot/cable/fixture colours change a little; physics does not follow colour. |
| Camera jitter | Per episode and per axis: ZED ±5 mm / ±1°; wrists ±3 mm / ±1.5°. Focal gain ±1.5%, principal point ±4 native pixels. Bounded normals centred on supplied calibration, own stream. |
| RGB | Mild brightness/contrast/saturation/hue/WB/gamma/exposure, noise, blur, JPEG, vignette, smooth frame exposure. Fixed per-camera ISP centres fitted to real tape median statistics; no image-wise histogram matching. Seed 0 bypasses all image effects/jitter. |

Plain MuJoCo C-library rigid ring, fixed housing and two passive slides; same native robot, home, gains, force limits and 20 Hz × 25 substeps of 2 ms as the twin. The housing-fixed support assumption, 55 g tape mass, panel thicknesses, friction and population frequencies remain unmeasured. Shape changes alter both visible and collision geometry and mass/inertia.

Policy cameras are `zed_left` 640×360, `left_wrist` 640×400, `right_wrist` 640×480. Each provides uint8 RGB, float32 metric image-plane depth (0 = no return), current intrinsics and OpenCV world camera pose. Native calibration resolutions are 1280×720, 1920×1200 and 640×480. Depth receives the same camera jitter; RGB-only sensor effects do not corrupt depth.

Success is the native drawn-geometry predicate: whole flat ring inside the top drawer, drawer within 4 mm of fully closed; tape linear speed <10 mm/s and spin <0.1 rad/s, drawer linear speed <5 mm/s and spin <0.1 rad/s, continuously for 0.5 s. Repeated reads do not advance the hold. Reset clears success. Object poses are read-only privileged observations, withheld by the harness vision profile. No task-specific privileged_code/pose-writer tool is registered.

The GL renderer remains schematic: fine print/cables, materials and close-ups retain image-feature gaps even after colour medians are centred. Calibration is supplied, not refitted. Appearance coverage and runtime validation are reported in the parent twin's `DR_REPORT.md` and `rss_task/CHECK.md`.

ACT training can opt into `StudentSensors(seed)` from `dr_observation.py` / `core/student_sensors.py`. It adds observation-only encoder/gripper offset/noise and buffered frame lag/hold. It is not installed on graph/privileged code observations and never changes action targets. API/examples and empirical checks are in the parent DR_README.md and checks/training_dr/.

## Current version of this environment (supersedes the values above where they differ)

- **Seed 0 is the nominal scene.** It is materialized from the `nominal` values, with no camera jitter or image effects. Nonzero seeds draw around it.
- **Command path:** every command passes through
  - a per-arm joint speed cap of 3 rad/s, applied jointly to all joints;
  - a gripper rate limit of 5 strokes/s;
  - first-order actuator dynamics: 25 ms for the arm, 30 ms for the gripper. Gains and force caps are unchanged.
- **Wrist cameras:** calibrated mounting; zed_left unchanged.
- **Appearance:**
  - the mat is white foam tiles with a 1-inch blue grid in about 60 % of draws;
  - the mat lies 5.5 cm toward the right arm and 1.5 cm farther than in the version above;
  - the YAM link2/link3 shells are white;
  - the backdrop is a room photo;
  - nominal lights have no hard shadows.
- **Tape and box draws** (nonzero seeds) are uniform over the ranges below; they supersede the tape and box values above.
- **Tape:**
  - nominal OD 93 mm, core opening 76 mm, width 24 mm, mass 55 g;
  - randomized OD 90–98 mm, ID 75–77 mm (ring wall 6.5–11.5 mm), width 20.4–27.6 mm, mass 47–63 g;
  - position x 0.300–0.380, y −0.145…−0.065 (nominal 0.337, −0.105); yaw −180…180°;
  - initial roll and pitch ±5° each; the roll starts with its lowest rim point on the mat and settles before the episode starts;
  - darker, less saturated blue (hue 0.596–0.644, saturation 0.46–0.78, value 0.58–0.82), light core (value 0.65–0.85).
- **Box:**
  - nominal 250 × 157 × 155 mm (two 75 mm compartments); randomized length 230–270 mm, width 144–170 mm, height 143–167 mm;
    mass 0.65–0.75 kg;
  - drawer and housing wall thickness ±15 %, drawer inner depth 88–100 %, front-panel ear height ±15 %, finger notch
    44–60 mm wide and 18.7–24 mm deep, compartment split ±2 mm;
  - nominal pose: housing centre at world x ≈ 0.610, y ≈ −0.580, yaw ≈ −10° (its front turned toward the left arm), about 1 cm closer to the robots and 5.5 cm toward the right arm than in the version above;
  - randomized pose: x ±15 mm, y ±20 mm, yaw ±5° around the nominal; roll and pitch ±2° each,
    with the lowest base corner on the mat;
  - the top drawer starts 180 mm open (randomized 160–200 mm);
  - the invisible rear proxy's front face is the border (x = 0.7455).
- **Arm start (nonzero seeds):** both arms start at home plus a per-joint offset drawn uniformly in ±0.05 rad (joints 2 and 3: 0…+0.05 rad, never below their lower limit); the arms are settled holding these targets before time zero. Seed 0 starts exactly at home.
- **Wide visual randomization:** about half of the nonzero seeds also get stronger lighting and image variation, visual-only clutter beyond the window and at the cell edges, occasional small visual-only distractors on the mat corners, mat stains, a tinted backdrop, a coloured label on the box or its top drawer, and camera motion blur. Everything added is visual only; physics is unchanged.
- **Calibration errors (per episode, nonzero seeds):** each camera's extrinsics (wrists about ±3 mm / ±1.5°, zed_left ±5 mm / ±0.5°), focal length ±1–2 %, principal point ±3–5 px and a small radial lens distortion; the right arm's base pose relative to the left (normal, sd 2 mm / 0.4°, bounded ±6 mm / ±1.2°); wider exposure and per-camera colour-gain spread. These are true per-episode camera variations: the reported intrinsics and camera poses are the ones used to render, depth is exact metric depth, and the lens distortion and image effects apply to the policy images only.
- **Arm joint errors:** a per-episode joint calibration bias (the servo lands at the commanded angle plus the bias; uniform up to ±0.12° per joint, both arms) and a per-move spread of the controllers' landing error. Joint readings are the true joint angles; the bias offsets where the servo lands relative to the command.
