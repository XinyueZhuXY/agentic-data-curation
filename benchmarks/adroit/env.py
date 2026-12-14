"""adroit adapter: make_env(task, obs="lowdim"|"image", cameras=None, size=224) -> Env.

Simulator: Gymnasium-Robotics' AdroitHandDoor-v1, the ADROIT hand (24-DoF Shadow hand) on a 4-DoF floating arm opening a
latched door. Actions: 28 absolute joint targets normalised to [-1, 1], in actuator order (arm 4, wrist 2, fingers 22);
100 Hz control. A reset draws the door's position from its seed. Success: the door hinge angle reaches 1.35 rad.

State vector: [time, qpos (30), qvel (30), door position (3)]. The door position is a model parameter, so it is part of
the state. The Env has the interface of benchmarks/robosuite_common/rsenv.py; `env.env` is the simulator object the shared
collection steps."""
from __future__ import annotations

import random
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from benchmarks.robosuite_common.rsenv import load_task_meta  # noqa: E402

BENCH = "adroit"
HORIZONS = {"door": 200}                       # the environment's registered episode length
CAMERAS = {"door": ["vil_camera", "fixed"]}    # the scene's two cameras
OPEN_ANGLE = 1.35
N_ROBOT = 28                                   # robot joints = actuators


class Simulator:
    """The gymnasium environment with the part of robosuite's `env.sim` interface that the shared code uses."""

    def __init__(self, env, gym_env):
        self.step = gym_env.step
        self.sim = self.model = self
        self.get_xml = env.scene_xml
        self.get_state = env.get_state                        # an array: .flatten() as in robosuite
        self.set_state_from_flattened = env.set_state

    def forward(self):
        """set_state already computes the derived quantities"""


class Env:
    def __init__(self, task="door", obs="lowdim", cameras=None, size=224, render=False):
        import gymnasium
        import gymnasium_robotics
        gymnasium.register_envs(gymnasium_robotics)
        self.task, self.horizon, self.obs_mode, self.size = task, HORIZONS[task], obs, int(size)
        self.cameras = list(cameras or CAMERAS[task])
        self.gym = gymnasium.make(load_task_meta(HERE, task)["env_name"]).unwrapped
        self.env = Simulator(self, self.gym)
        self._renderers = {}
        self.t = 0

    def handles(self):
        return self.gym.model, self.gym.data

    def reset(self, seed=None):
        if seed is not None:
            np.random.seed(seed % (2 ** 32))
            random.seed(seed)
        self.gym.reset(seed=seed)
        self.t = 0
        return self.observation()

    def observation(self):
        palm = self.gym.data.site("S_grasp")
        o = {"hand_qpos": self.gym.data.qpos[:N_ROBOT].copy(), "palm_pos": palm.xpos.copy(), "palm_xmat": palm.xmat.copy()}
        if self.obs_mode == "image":
            o.update({f"{c}_image": self.render(c, self.size, self.size) for c in self.cameras})
        return o

    def step(self, action):
        _, reward, _, _, info = self.gym.step(np.asarray(action, dtype=np.float64))
        self.t += 1
        ok = self.success()
        return self.observation(), bool(ok or self.t >= self.horizon), dict(info, reward=float(reward), success=ok, t=self.t)

    def success(self) -> bool:
        return bool(self.gym.data.joint("door_hinge").qpos[0] >= OPEN_ANGLE)

    def get_state(self):
        m, d = self.handles()
        return np.concatenate([[d.time], d.qpos, d.qvel, m.body_pos[self.gym.door_body_id]])

    def set_state(self, s):
        m, d = self.handles()
        d.time = s[0]
        d.qpos[:], d.qvel[:], m.body_pos[self.gym.door_body_id] = np.split(np.asarray(s)[1:], [m.nq, m.nq + m.nv])
        mujoco.mj_forward(m, d)

    def reset_to(self, state):
        """Restore a recorded state; the state vector holds the whole scene."""
        self.set_state(state["states"])

    def restore(self, demo, state):
        """Load the scene of a recorded demonstration at a recorded state."""
        self.set_state(state)

    def privileged(self) -> dict:
        return {b: {"pos": self.gym.data.body(b).xpos.tolist(), "quat_wxyz": self.gym.data.body(b).xquat.tolist()}
                for b in ("frame", "door", "latch", "table")}

    def render(self, camera="vil_camera", h=256, w=256):
        if (h, w) not in self._renderers:
            self._renderers[h, w] = mujoco.Renderer(self.gym.model, h, w)
        r = self._renderers[h, w]
        r.update_scene(self.gym.data, camera=camera)
        return r.render().copy()

    def scene_xml(self) -> str:
        """The scene as one XML string: the task's MJCF with its includes expanded, absolute asset paths, the environment's
        actuator gains and this scene's door position. Visual geoms of group 0 go to group 2, so that a renderer that
        hides robosuite's collision group 0 still draws them."""
        import gymnasium_robotics
        m = self.gym.model
        folder = Path(gymnasium_robotics.__file__).parent / "envs" / "assets" / "adroit_hand"
        spec = mujoco.MjSpec.from_file(str(folder / f"adroit_{self.task}.xml"))
        spec.meshdir, spec.texturedir = str(folder / "resources" / "meshes"), str(folder / "resources" / "textures")
        for a in spec.actuators:
            a.gainprm[:3], a.biasprm[:3] = m.actuator(a.name).gainprm[:3], m.actuator(a.name).biasprm[:3]
        spec.body("frame").pos = m.body_pos[self.gym.door_body_id].copy()
        for g in spec.geoms:
            if g.group == 0:
                g.group = 2
        spec.compile()
        return spec.to_xml()

    @property
    def action_dim(self) -> int:
        return N_ROBOT

    def close(self):
        for r in self._renderers.values():
            r.close()
        self._renderers = {}

    # ---- hooks of the shared collection (benchmarks/robosuite_common/graph_collect.py)
    def gap_connector(self, stepper=None, seed=None):
        from benchmarks.adroit.gap_connector import AdroitConnector
        return AdroitConnector(self, stepper, seed)

    def perturber(self, specs, active, rng, noise):
        from benchmarks.adroit.perturb import Perturber
        return Perturber(self, specs, active, rng, noise)


make_env = Env
