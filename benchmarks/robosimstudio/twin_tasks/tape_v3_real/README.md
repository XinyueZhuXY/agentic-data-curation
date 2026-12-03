# Tape in Drawer task package (RoboSimStudio)

Task id `tape_v3_real/nominal_dr` under the task root `benchmarks/robosimstudio/twin_tasks`, a simulation digital twin
of a real bimanual i2rt YAM cell. A tape roll lies flat on the mat and the top drawer of a two-drawer box starts
pulled open. The goal is the tape flat inside the top drawer and the drawer closed.

Physics: the native MJCF (`core/assets/native_scene.xml`) stepped by MuJoCo's C library on the CPU, 25 substeps of
2 ms per 20 Hz control step; RoboSimStudio supplies the scene handles, state, kinematics and tools. Arms are `left` /
`right` (arm ids 0 / 1), six joints each; the 14-D policy action uses the gripper OPEN fraction (1 = open).

Command path (`core/real_control.py`, `core/real_arm_a1.py`): the steps the real cell applies to a command, a joint
speed cap of 3 rad/s per arm, a gripper rate limit of 5 strokes/s, and a tracking model of the arm controller with a
per-episode joint calibration bias.

Cameras: `zed_left` 640x360, `left_wrist` 640x400, `right_wrist` 640x480, RGB-D with per-episode intrinsics and
OpenCV camera poses, rendered with the episode's camera jitter and image effects (`rendering.py`). Each frame also
carries the frame without image effects (`rgb_raw`), which privileged code perceives.

Appearance (`core/realcell.py`, `core/wide_dr.py`): the mat, desk and backdrop carry textures of the real cell, the
near-field fixtures are 3D geometry, and every seed draws materials, colours and lighting around them.

Success (`nominal_dr.task`, `core/dr_checker.py`): the whole flat ring inside the top drawer and the drawer less than
4 mm open, with tape and drawer at rest (tape < 10 mm/s and < 0.1 rad/s, drawer < 5 mm/s and < 0.1 rad/s) for
0.5 s of simulated time.

Randomization: seed 0 is the nominal scene; every other seed draws the realistic profile (`randomization.md`,
full distributions in `core/randomization.yaml`). Each seed changes the model, so a reset rebuilds when the seed
changes. Per-seed scene variants are written to `core/assets/dr/` (with a lock per seed) and can be deleted; they
are rebuilt deterministically.

Policy sensor model: `dr_observation.StudentSensors(seed)` (`core/student_sensors.py`) adds the per-episode joint
calibration bias, encoder and gripper offsets, per-step reading noise and per-camera frame lag to what the policy sees,
in the demonstrations and at evaluation alike. Privileged code never sees it, and it never changes actions.
