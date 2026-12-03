"""LIBERO-10 (LIBERO-Long) behind the benchmark Env interface (hf-libero 0.1.4, robosuite 1.4.0).

    env = make_env("libero_10/3", obs="image")      # or a task index / task name; "libero_10" = task 0
    obs = env.reset(seed, init_state=None)           # official init state if given, else LIBERO's placement sampler
    obs, done, info = env.step(a)

Tasks: the 10 tasks of libero.libero.benchmark "libero_10" in their official order.
Action (7, float in [-1, 1]): OSC_POSE delta [dx, dy, dz, droll, dpitch, dyaw] (scaled by the controller to
0.05 m / 0.5 rad per step) + gripper (-1 open, +1 close). Control rate 20 Hz.
Observation: images {"image": agentview 256x256x3, "image2": wrist 256x256x3} rotated 180 deg to be upright (the
official HDF5 frames are stored upside down; policies/to_lerobot.py --rot180 matches); state (8) = eef pos (3) +
eef axis-angle (3) + gripper qpos (2), the HDF5 "ee_states" + "gripper_states".
After reset the env runs 10 no-op steps (gripper open) so objects settle (openpi / LeRobot LIBERO protocol); they are
not counted in the step budget. Max steps per episode: 520. Success: LIBERO's goal predicates (env.check_success()).
"""

from __future__ import annotations

import importlib.util
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

SUITE = "libero_10"
MAX_STEPS = 520
NUM_WAIT = 10
RES = 256  # the LeRobot LIBERO dataset (lerobot/libero) resolution
DUMMY_ACTION = np.array([0, 0, 0, 0, 0, 0, -1], dtype=np.float32)
# camera names = LeRobot LIBERO convention (observation.images.image / image2)
CAMERAS = {"image": "agentview_image", "image2": "robot0_eye_in_hand_image"}
# LIBERO appends its fixture samplers on every hard reset, so a reused env re-randomizes fixtures (cabinet, stove,
# microwave move up to ~1.5 cm on tasks 3/8/9) depending on how many episodes it ran: every episode of collect.py,
# graph_collect.py and eval.py gets a newly built env.
FRESH_ENV_PER_EPISODE = True
GRAPH_OBS = "image"   # GaP collects record the policy's camera frames live from the lockstep benchmark Env
GAP_TASKS = Path(__file__).resolve().parents[2] / "sim_adapters" / "tasks" / "libero"


def _libero_root() -> str:
    """Directory holding libero/libero (a LIBERO checkout, or the site-packages of hf-libero)."""
    root = os.environ.get("LIBERO_ROOT")
    if root:
        return root
    spec = importlib.util.find_spec("libero")   # a LIBERO checkout's libero/ is a namespace package (no origin)
    pkg = Path(spec.origin).parent if spec.origin else Path(list(spec.submodule_search_locations)[0])
    return str(pkg.resolve().parent)


def graph_harness(task) -> dict:
    """How graph_collect runs LIBERO-10 GaP privileged code: the vision profile of sim_adapters on task spec
    sim_adapters/tasks/libero/libero10_tK.json (the two policy cameras as calibrated RGB-D, no sim.* tools). A program
    folder only contributes its workflow/."""
    k = task_index(task)
    spec = json.loads((GAP_TASKS / f"libero10_t{k}.json").read_text())
    spec["environment"]["libero_root"] = _libero_root()
    tdir = Path(tempfile.gettempdir()) / f"libero_gap_tasks_{os.getuid()}"
    tdir.mkdir(parents=True, exist_ok=True)
    tfile = tdir / f"libero10_t{k}.json"
    tmp = tfile.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(spec, indent=2))
    tmp.replace(tfile)
    return {"self_learning": {"task": str(tfile), "profile": "vision", "render_gpu": 0},
            "env": {}, "sys_path": []}


def record_obs(obs: dict) -> dict:
    """One step of an Env observation in the official LIBERO HDF5 layout (frames upside down, OpenGL convention)."""
    out = {}
    if "images" in obs:   # low-dim Envs (checks) have no frames
        out = {"agentview_rgb": np.ascontiguousarray(obs["images"]["image"][::-1, ::-1]),
               "eye_in_hand_rgb": np.ascontiguousarray(obs["images"]["image2"][::-1, ::-1])}
    out.update(ee_states=obs["state"][:6].astype(np.float64), gripper_states=obs["state"][6:8].astype(np.float64))
    return out


def _ensure_config() -> None:
    default = os.path.join(os.environ.get("DATA_ROOT", os.path.expanduser("~/.libero")), "libero", "config")
    cfg_dir = os.environ.setdefault("LIBERO_CONFIG_PATH", default)
    path = os.path.join(cfg_dir, "config.yaml")
    if os.path.isfile(path):
        # keep a config whose task files exist; rewrite one that names a checkout that is gone (a moved or
        # reinstalled LIBERO)
        lines = dict(l.split(":", 1) for l in open(path).read().splitlines() if ":" in l)
        if os.path.isdir(lines.get("bddl_files", "").strip()):
            return
    root = os.path.join(_libero_root(), "libero", "libero")
    datasets = os.path.join(os.path.dirname(cfg_dir), "datasets")
    os.makedirs(cfg_dir, exist_ok=True)
    with open(path, "w") as f:
        f.write(f"benchmark_root: {root}\nbddl_files: {root}/bddl_files\ninit_states: {root}/init_files\n"
                f"datasets: {datasets}\nassets: {root}/assets\n")


def suite():
    _ensure_config()
    from libero.libero import benchmark
    return benchmark.get_benchmark_dict()[SUITE]()


def task_index(task) -> int:
    if isinstance(task, (int, np.integer)):
        return int(task)
    s = str(task)
    if "/" in s:
        return int(s.split("/")[1])
    if s == SUITE:
        return 0
    b = suite()
    names = [b.get_task(i).name for i in range(b.n_tasks)]
    return names.index(s)


def quat2axisangle(quat: np.ndarray) -> np.ndarray:
    q = np.array(quat, dtype=np.float64)
    q[3] = np.clip(q[3], -1.0, 1.0)
    den = np.sqrt(1.0 - q[3] * q[3])
    if np.isclose(den, 0.0):
        return np.zeros(3)
    return q[:3] * 2.0 * np.arccos(q[3]) / den


class LiberoEnv:
    action_dim = 7
    fps = 20

    def __init__(self, task, obs: str = "image", cameras=None, size: int = RES):
        _ensure_config()
        from libero.libero import get_libero_path
        from libero.libero.envs import OffScreenRenderEnv

        b = suite()
        self.task_id = task_index(task)
        self.task = b.get_task(self.task_id)
        self.language = self.task.language
        self.max_steps = MAX_STEPS
        self.horizon = MAX_STEPS          # robosuite_common naming (collect)
        self.obs_mode = obs
        self.cameras = list(cameras or (CAMERAS if obs == "image" else []))
        bddl = os.path.join(get_libero_path("bddl_files"), self.task.problem_folder, self.task.bddl_file)
        self._env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=size, camera_widths=size)
        self._init_states = b.get_task_init_states(self.task_id)
        self._ok = False
        self._raw = None

    @property
    def init_states(self) -> np.ndarray:
        return self._init_states

    def reset(self, seed: int, init_state: int | np.ndarray | None = None) -> dict:
        self._env.seed(int(seed))
        self._env.reset()
        self.reset_state = self._env.get_sim_state().copy()   # the scene before init_state and the settle steps
        if init_state is not None:
            state = self._init_states[init_state] if np.ndim(init_state) == 0 else init_state
            self._raw = self._env.set_init_state(state)
        for _ in range(NUM_WAIT):
            self._raw, _, _, _ = self._env.step(DUMMY_ACTION)
        self._ok = False
        return self._obs()

    def step(self, action) -> tuple[dict, bool, dict]:
        self._raw, reward, done, info = self._env.step(np.asarray(action, dtype=np.float64))
        self._ok = self._ok or bool(done) or bool(self._env.check_success())
        return self._obs(), self._ok, {"reward": float(reward), "success": self._ok}

    def success(self) -> bool:
        return self._ok

    def get_state(self) -> np.ndarray:
        return self._env.get_sim_state().copy()

    def set_state(self, s) -> None:
        self._raw = self._env.set_init_state(np.asarray(s))

    def privileged(self) -> dict[str, Any]:
        inner = self._env.env
        sim = inner.sim
        out = {}
        for name, bid in getattr(inner, "obj_body_id", {}).items():
            out[name] = np.concatenate([sim.data.body_xpos[bid], sim.data.body_xquat[bid]]).copy()
        return out

    @property
    def env(self):
        """the robosuite environment inside LIBERO's wrapper (perturbations)"""
        return self._env.env

    def model_xml(self) -> str:
        """The current episode's MuJoCo model as XML (replay: set_state on this model)."""
        return self._env.env.sim.model.get_xml()

    def render(self, camera: str = "agentview", h: int = 256, w: int = 256) -> np.ndarray:
        img = self._env.env.sim.render(camera_name=camera, height=h, width=w)
        return img[::-1, ::-1].copy()

    def _obs(self) -> dict:
        o = self._raw
        state = np.concatenate([o["robot0_eef_pos"], quat2axisangle(o["robot0_eef_quat"]),
                                o["robot0_gripper_qpos"]]).astype(np.float32)
        out = {"state": state}
        if self.cameras:
            out["images"] = {c: np.ascontiguousarray(o[CAMERAS[c]][::-1, ::-1]) for c in self.cameras}
        return out

    def close(self) -> None:
        self._env.close()


def make_env(task, obs: str = "image", cameras=None, **kw) -> LiberoEnv:
    return LiberoEnv(task, obs=obs, cameras=cameras, **kw)
