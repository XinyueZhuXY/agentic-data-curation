"""Shared definitions of the RoboSimStudio settings.

Two tasks share one bimanual i2rt YAM cell (two 6-joint arms with grippers, cameras zed_left, left_wrist and
right_wrist, MuJoCo physics on the CPU, 20 Hz control). TASKS below lists, per task, the task package, the GaP task
file, the held-out and development scene seeds, the evaluation horizon, the policy image sizes, the profile its
privileged code runs under and the policy sensor model. `select(task)` makes one of them the task of this process and
of the processes it starts (ROBOSIMSTUDIO_TASK); the module-level names (TASK_FILE, RSS_TASK, OBJECTS, ...) are those
of the selected task.

    insert_plate     twin_tasks/insert_plate_real/nominal_dr   camera-aspect images at width 320, hybrid profile
    tape_in_drawer   twin_tasks/tape_v3_real/nominal_dr        camera-aspect images at width 320, hybrid profile

The policy (ACT) sees what the cell's real rig gives: the task's three policy cameras (zed_left 640x360, left_wrist
640x400, right_wrist 640x480; RGB with the episode's own randomization, camera jitter, lens and image effects, as
env.get_observation() returns them), each resized with cv2.INTER_AREA to the task's policy image size (hw(camera)),
plus the 14-D proprioception [left joints(6), left gripper opening, right joints(6), right gripper opening]. Actions
are the 14-D absolute command [qL(6), openL, qR(6), openR] (gripper 1 = open), one per 20 Hz control step, applied
with RssEpisode.apply_policy_action. The same function builds the policy's inputs when recording demonstrations and
when evaluating, so training and evaluation images are identical by construction.

Policy sensor model: the task's own StudentSensors adds per-episode encoder and gripper offsets, per-step reading
noise and per-camera frame lag and hold to the policy's inputs, seeded by the scene seed and indexed by control step
(0 = the reset frame), in the demonstrations (build_demos.py) and at every evaluation step (rollout.py). Privileged
code never sees it; actions are never changed. POLICY_SENSORS=0 turns it off (reference evaluations only; the
released numbers use it).

Imported by the RoboSimStudio interpreter (collect / evaluate) and by the policy interpreter (no simulator imports).
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
TASK_ROOTS = {"twin_tasks": HERE / "twin_tasks"}
TASK_DIR = REPO / "sim_adapters" / "tasks" / "robosimstudio"

CAMERAS = ("zed_left", "left_wrist", "right_wrist")
IMAGE_KEYS = tuple(f"{c}_rgb" for c in CAMERAS)
STATE_DIM = 14
ACTION_DIM = 14
HELDOUT_N = 200
DEV_MAX = 100_000
COLLECT_HORIZON = 3000
# each camera at its own aspect ratio and width 320, (H, W): 16:9, 16:10 and 4:3, whole frame, no crop or padding.
# LeRobot ACT encodes each camera separately with its own 2-D position embedding, so the sizes may differ.
NATIVE320 = {"zed_left": (180, 320), "left_wrist": (200, 320), "right_wrist": (240, 320)}

# Per task. objects: privileged object poses recorded for analysis only (never a policy input). heldout0 / dev0: first
# seed of the 200 held-out evaluation scenes / of the development scenes (dev0 + i). eval_horizon: control steps of an
# evaluation episode. reserved: seed ranges no demonstration collection may use. root: the task root holding the task
# package. sensors: (module file under the root, sha256, module name or None to load the file alone).
TASKS = {
    "insert_plate": dict(
        setting="robosimstudio_insert_plate_act", env_name="Insert_NominalDR", root="twin_tasks",
        rss_task="insert_plate_real/nominal_dr",
        objects=("plate", "holder", "boxes"), profile="hybrid", image_hw=NATIVE320,
        heldout0=249_000_000, dev0=249_100_000, eval_horizon=3000,   # the task's own limit
        reserved=[(249_200_000, 249_600_000, "privileged code development and final check")],
        sensors=("tape_v3_real/core/student_sensors.py",
                 "bd89440dfc19ed96ebdf262e0ebd9a1b298cb1d79814bade30a0b8f6f6a1f4fa", "tape_v3_real.core.student_sensors")),
    "tape_in_drawer": dict(
        setting="robosimstudio_tape_in_drawer_act", env_name="Tape_NominalDR", root="twin_tasks",
        rss_task="tape_v3_real/nominal_dr",
        objects=("tape", "drawer_box", "top_drawer"), profile="hybrid", image_hw=NATIVE320,
        heldout0=245_000_000, dev0=245_100_000, eval_horizon=3000,
        reserved=[(245_200_000, 245_500_000, "privileged code development and final check")],
        sensors=("tape_v3_real/core/student_sensors.py",
                 "bd89440dfc19ed96ebdf262e0ebd9a1b298cb1d79814bade30a0b8f6f6a1f4fa", "tape_v3_real.core.student_sensors")),
}
DEFAULT_TASK = "insert_plate"


def task_file(name: str) -> Path:
    return TASK_DIR / f"{name}.json"


def task_name(task) -> str:
    """A task given by name or by its GaP task file."""
    if str(task) in TASKS:
        return str(task)
    stem = Path(str(task)).stem
    if stem in TASKS and Path(str(task)).resolve() == task_file(stem).resolve():
        return stem
    raise SystemExit(f"unknown RoboSimStudio task {task!r}: expected one of {sorted(TASKS)}")


def select(task) -> str:
    """Make `task` (a name or its task file) the task of this process and of the processes it starts."""
    global TASK, SETTING, ENV_NAME, TASK_FILE, RSS_TASK, OBJECTS, PROFILE, IMAGE_HW, HELDOUT0, DEV0, EVAL_HORIZON
    global RESERVED, SENSORS_FILE, SENSORS_SHA256, SENSORS_MODULE, TASK_ROOT
    TASK = task_name(task)
    t = TASKS[TASK]
    SETTING, ENV_NAME, RSS_TASK, OBJECTS, PROFILE = t["setting"], t["env_name"], t["rss_task"], t["objects"], t["profile"]
    TASK_FILE = task_file(TASK)
    TASK_ROOT = TASK_ROOTS[t["root"]]
    IMAGE_HW = dict(t["image_hw"])
    HELDOUT0, DEV0, EVAL_HORIZON = t["heldout0"], t["dev0"], t["eval_horizon"]
    RESERVED = [(HELDOUT0, HELDOUT0 + HELDOUT_N, "held-out evaluation"), (DEV0, DEV0 + DEV_MAX, "development"),
                *t["reserved"]]
    SENSORS_FILE, SENSORS_SHA256, SENSORS_MODULE = TASK_ROOT / t["sensors"][0], t["sensors"][1], t["sensors"][2]
    os.environ["ROBOSIMSTUDIO_TASK"] = TASK
    return TASK


select(os.environ.get("ROBOSIMSTUDIO_TASK") or DEFAULT_TASK)


def hw(cam: str) -> tuple[int, int]:
    """The policy image size (H, W) of a camera (or of its image key) for the selected task."""
    return IMAGE_HW[cam.removesuffix("_rgb")]


def resize(rgb: np.ndarray, cam: str) -> np.ndarray:
    """One camera frame -> the policy image of that camera (cv2.INTER_AREA, whole frame)."""
    import cv2

    h, w = hw(cam)
    return cv2.resize(np.ascontiguousarray(rgb), (w, h), interpolation=cv2.INTER_AREA)


def tile(images: dict) -> np.ndarray:
    """The cameras side by side for a video (frames of unequal height are padded with black at the bottom)."""
    H = max(images[c].shape[0] for c in CAMERAS)
    return np.concatenate([np.pad(images[c], ((0, H - images[c].shape[0]), (0, 0), (0, 0))) for c in CAMERAS], axis=1)


def proprio(obs: dict) -> np.ndarray:
    return np.concatenate([np.asarray(obs["robot_joint_pos_0"], dtype=np.float32)[:7],
                           np.asarray(obs["robot_joint_pos_1"], dtype=np.float32)[:7]])


def policy_inputs(obs: dict) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """(images {camera: HxWx3 uint8, hw(camera)}, state (14,) float32) from an RssEpisode observation."""
    images = {c: resize(np.asarray(obs[c]["images"]["rgb"], dtype=np.uint8), c) for c in CAMERAS}
    return images, proprio(obs)


def sensors_on() -> bool:
    return os.environ.get("POLICY_SENSORS", "1") == "1"


class Sensors:
    """One episode's StudentSensors behind one call convention: state_track(states [T,14]), images({cam: frame},
    step), observe(state14, {cam: frame}, step) -> {state, images}, write_log(path). Steps are control steps,
    0 = the reset frame, consecutive."""

    def __init__(self, inner):
        self.inner = inner

    def state_track(self, states):
        return self.inner.state_track(states)

    def images(self, images, step):
        return self.inner.lag_images(images, step=int(step))

    def observe(self, state, images, step):
        return self.inner.observe(state, images, step=int(step))

    def write_log(self, path):
        return self.inner.save_log(path)


def student_sensors(seed: int) -> Sensors:
    """A fresh StudentSensors(seed) for one episode (checks the helper file's sha256 first)."""
    import hashlib
    import importlib.util
    import sys

    sha = hashlib.sha256(SENSORS_FILE.read_bytes()).hexdigest()
    if sha != SENSORS_SHA256:
        raise RuntimeError(f"{SENSORS_FILE} sha256 {sha} != {SENSORS_SHA256}")
    if SENSORS_MODULE:   # a module of its task package (it imports the cell's joint bias from the package)
        import importlib

        if str(TASK_ROOT) not in sys.path:
            sys.path.append(str(TASK_ROOT))
        mod = importlib.import_module(SENSORS_MODULE)
        if Path(mod.__file__).resolve() != SENSORS_FILE.resolve():
            raise RuntimeError(f"{SENSORS_MODULE} resolves to {mod.__file__}, not {SENSORS_FILE}")
        return Sensors(mod.StudentSensors(int(seed)))
    name = f"_tape_student_sensors_{sha[:12]}"
    mod = sys.modules.get(name)
    if mod is None:
        spec = importlib.util.spec_from_file_location(name, SENSORS_FILE)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return Sensors(mod.StudentSensors(int(seed)))


def check_seeds(seeds) -> None:
    import sys

    for s in seeds:
        for lo, hi, what in RESERVED:
            if lo <= s < hi:
                sys.exit(f"seed {s} is in the reserved {what} range {lo}-{hi - 1}")
