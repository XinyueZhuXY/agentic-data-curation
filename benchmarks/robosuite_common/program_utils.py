"""Task-agnostic helpers for scripted privileged code on robosuite-family tasks (robomimic, MimicGen, LIBERO).

    import program_utils as tu           # copy this file into your privileged code folder (or import it from there)
    def make_program(env):
        tu.configure(env)               # once: reads the controller of every arm from the live environment
        ...
    tu.move_to(obs, pos, quat)          # 6 numbers for one arm; tu.action((d0, tu.gripper_open())) -> full action

Nothing here is a task solution: no grasp poses, no task steps. What to reach, and when, is the job of the privileged code.

Conventions (checked on every task; the per-task tables in reference/scripted_privileged_code.md list the values):
  - Positions: metres, WORLD frame (obs["robotN_eef_pos"], env.privileged()[name]["pos"]).
  - Orientations: obs["robotN_eef_quat"] is (x, y, z, w); env.privileged()[name]["quat_wxyz"] is (w, x, y, z).
    Every function here takes and returns (x, y, z, w); wxyz_to_xyzw() converts privileged poses, and
    object_pose(env, name) returns (pos, quat xyzw) whatever the benchmark's privileged() format.
  - LIBERO: the obs of the privileged code has no robot keys, only "state" = eef pos (3), eef axis-angle (3), finger joints (2);
    eef() / reached() / gripper_opening() read it from there (robot0 only).
  - Actions: per arm [6 arm numbers, 1 gripper number]; arms in env.robots order (robot0 then robot1).
    The arm numbers are OSC_POSE deltas [dx, dy, dz, dax, day, daz] (axis-angle rotation); configure() reads the
    controller's input/output ranges and reference frame, and move_to() inverts exactly that mapping.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

GRIPPER_CLOSE_SIGN = {"PandaGripper": 1.0}    # robosuite PandaGripper.format_action: -1 => open, +1 => closed


# ---------------------------------------------------------------- quaternions (x, y, z, w)
def wxyz_to_xyzw(q) -> np.ndarray:
    q = np.asarray(q, float)
    return np.array([q[1], q[2], q[3], q[0]])


def quat_mul(a, b) -> np.ndarray:
    x1, y1, z1, w1 = a
    x2, y2, z2, w2 = b
    return np.array([w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2, w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2])


def quat_conj(q) -> np.ndarray:
    return np.array([-q[0], -q[1], -q[2], q[3]])


def quat_to_axis_angle(q) -> np.ndarray:
    """rotation vector (axis * angle, radians) of a quaternion, the short way round"""
    q = np.asarray(q, float) / np.linalg.norm(q)
    if q[3] < 0:
        q = -q
    s = np.linalg.norm(q[:3])
    if s < 1e-9:
        return np.zeros(3)
    return q[:3] / s * 2.0 * np.arctan2(s, q[3])


def axis_angle_to_quat(v) -> np.ndarray:
    v = np.asarray(v, float)
    a = np.linalg.norm(v)
    if a < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0])
    return np.concatenate([np.sin(a / 2) * v / a, [np.cos(a / 2)]])


def quat_to_mat(q) -> np.ndarray:
    x, y, z, w = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def rotation_error(current_xyzw, target_xyzw) -> np.ndarray:
    """world-frame rotation vector that turns the current orientation into the target"""
    return quat_to_axis_angle(quat_mul(np.asarray(target_xyzw, float), quat_conj(np.asarray(current_xyzw, float))))


def rotated(q_xyzw, world_rotvec) -> np.ndarray:
    """q turned by the world-frame rotation vector world_rotvec (radians)"""
    return quat_mul(axis_angle_to_quat(world_rotvec), np.asarray(q_xyzw, float))


# ---------------------------------------------------------------- the live controller
@dataclass
class Arm:
    """one arm's controller, read from the environment"""
    index: int
    controller: str            # controller class
    in_min: np.ndarray         # action range the controller accepts (6)
    in_max: np.ndarray
    out_min: np.ndarray        # what that range maps to: metres (3) and radians (3) per control step
    out_max: np.ndarray
    frame: str                 # "world" or "base": the frame the deltas are expressed in
    base_rot: np.ndarray       # robot base orientation (world <- base), used when frame == "base"
    gripper: str               # gripper class
    close_sign: float          # gripper number that closes (+1 for the Panda gripper)
    offset: int                # where this arm's 7 numbers start in the full action
    control_freq: float        # control steps per second

    def to_action(self, delta_world: np.ndarray) -> np.ndarray:
        """invert the controller's scale_action: wanted (metres, radians) delta -> action numbers (unclipped)"""
        d = np.asarray(delta_world, float).copy()
        if self.frame == "base":
            d[:3], d[3:] = self.base_rot.T @ d[:3], self.base_rot.T @ d[3:]
        scale = (self.out_max - self.out_min) / (self.in_max - self.in_min)
        return (d - (self.out_max + self.out_min) / 2) / scale + (self.in_max + self.in_min) / 2


_ARMS: list[Arm] = []


def _arm_controller(robot):
    if hasattr(robot, "composite_controller"):                              # robosuite >= 1.5
        parts = robot.composite_controller.part_controllers
        name = next(k for k in parts if "gripper" not in k and k not in ("base", "torso", "head"))
        return parts[name], robot.gripper[name] if isinstance(robot.gripper, dict) else robot.gripper
    return robot.controller, robot.gripper                                  # robosuite 1.4


def raw_env(env):
    """the robosuite environment inside a benchmark wrapper (rsenv.Env.env, LiberoEnv._env.env, or env itself)"""
    for _ in range(4):
        if all(hasattr(env, k) for k in ("robots", "sim", "control_freq", "action_dim")):
            return env
        env = getattr(env, "env", None) or getattr(env, "_env", None)
        if env is None:
            break
    raise RuntimeError("no robosuite environment found inside this env")


def object_pose(env, name: str) -> tuple[np.ndarray, np.ndarray]:
    """(position, quaternion xyzw) of a body from env.privileged(): {"pos", "quat_wxyz"} (robomimic, MimicGen) or a
    7-vector pos + quat (w, x, y, z) (LIBERO)"""
    v = env.privileged()[name]
    if isinstance(v, dict):
        return np.asarray(v["pos"], float), wxyz_to_xyzw(v["quat_wxyz"])
    v = np.asarray(v, float)
    return v[:3], wxyz_to_xyzw(v[3:7])


def configure(env) -> list[Arm]:
    """Read every arm's controller from the live environment (the benchmark's env or the raw robosuite env) and make
    the helpers below use it. Call once before move_to (make_program(env), or a LIBERO Program's first __call__).
    Raises if a controller is not an OSC_POSE delta controller."""
    raw = raw_env(env)
    arms, offset = [], 0
    for i, rb in enumerate(raw.robots):
        c, g = _arm_controller(rb)
        name = type(c).__name__
        delta = getattr(c, "input_type", None) == "delta" if hasattr(c, "input_type") else bool(getattr(c, "use_delta", False))
        if name != "OperationalSpaceController" or not delta or int(getattr(c, "control_dim", 6)) != 6 \
                or getattr(c, "impedance_mode", "fixed") != "fixed" or not getattr(c, "use_ori", True):
            raise RuntimeError(f"robot{i}: {name} (delta={delta}, control_dim={getattr(c, 'control_dim', None)}) is not "
                               "the OSC_POSE delta controller these helpers support")
        frame = getattr(c, "input_ref_frame", None) or "world"             # robosuite 1.4 OSC: world-frame deltas
        bid = raw.sim.model.body_name2id(rb.robot_model.root_body)
        gname = type(g).__name__
        if gname not in GRIPPER_CLOSE_SIGN:
            raise RuntimeError(f"robot{i}: unknown gripper {gname}")
        arms.append(Arm(i, name, np.asarray(c.input_min, float) * np.ones(6), np.asarray(c.input_max, float) * np.ones(6),
                        np.asarray(c.output_min, float) * np.ones(6), np.asarray(c.output_max, float) * np.ones(6),
                        frame, np.array(raw.sim.data.body_xmat[bid]).reshape(3, 3), gname, GRIPPER_CLOSE_SIGN[gname],
                        offset, float(raw.control_freq)))
        offset += 6 + int(g.dof)
    if offset != int(raw.action_dim):
        raise RuntimeError(f"action layout {offset} != env.action_dim {raw.action_dim}")
    _ARMS[:] = arms
    return arms


def arms() -> list[Arm]:
    if not _ARMS:
        raise RuntimeError("call program_utils.configure(env) first (once, in make_program)")
    return _ARMS


# ---------------------------------------------------------------- arm commands
def eef(obs, arm: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """(position, quaternion xyzw) of arm `arm`'s end effector, world frame"""
    if f"robot{arm}_eef_pos" in obs:
        return np.asarray(obs[f"robot{arm}_eef_pos"], float), np.asarray(obs[f"robot{arm}_eef_quat"], float)
    st = np.asarray(obs["state"], float)                                     # LIBERO: pos, axis-angle, fingers
    return st[:3].copy(), axis_angle_to_quat(st[3:6])


def move_to(obs, target_pos, target_quat=None, arm: int = 0, gain: float = 1.0, max_step: float = 1.0) -> np.ndarray:
    """6 action numbers moving arm `arm`'s hand toward target_pos (metres, world) and, if given, target_quat (x, y, z,
    w; the same frame as obs["robotN_eef_quat"]); without target_quat the orientation is held. gain scales the step
    (1 = the whole remaining error in one step, as far as the controller's per-step range allows); max_step caps each
    number's magnitude as a fraction of the controller's input range (1 = the full range)."""
    A = arms()[arm]
    p, q = eef(obs, arm)
    d = np.zeros(6)
    d[:3] = gain * (np.asarray(target_pos, float) - p)
    if target_quat is not None:
        d[3:] = gain * rotation_error(q, target_quat)
    a = A.to_action(d)
    mid, half = (A.in_max + A.in_min) / 2, (A.in_max - A.in_min) / 2
    return np.clip(a, mid - max_step * half, mid + max_step * half)


def hold(arm: int = 0) -> np.ndarray:
    """6 action numbers that ask for no motion"""
    return arms()[arm].to_action(np.zeros(6))


def gripper_close(arm: int = 0) -> float:
    return arms()[arm].close_sign


def gripper_open(arm: int = 0) -> float:
    return -arms()[arm].close_sign


def gripper(close: bool, arm: int = 0) -> float:
    return gripper_close(arm) if close else gripper_open(arm)


def action(*per_arm: tuple) -> np.ndarray:
    """the full action from (6 arm numbers, gripper number) per arm, in robot order: action((d0, g0)) or
    action((d0, g0), (d1, g1))"""
    return np.concatenate([np.concatenate([np.asarray(d, float), [float(g)]]) for d, g in per_arm])


def reached(obs, target_pos, pos_tol: float = 0.005, target_quat=None, rot_tol: float = np.radians(3), arm: int = 0) -> bool:
    """the hand is within pos_tol metres of target_pos (and within rot_tol radians of target_quat, if given)"""
    p, q = eef(obs, arm)
    if np.linalg.norm(np.asarray(target_pos, float) - p) > pos_tol:
        return False
    return target_quat is None or np.linalg.norm(rotation_error(q, target_quat)) <= rot_tol


def gripper_opening(obs, arm: int = 0) -> float:
    """distance between the two finger joints, metres (Panda: about 0.08 open, 0 closed on nothing)"""
    g = np.asarray(obs[f"robot{arm}_gripper_qpos"] if f"robot{arm}_gripper_qpos" in obs else obs["state"][6:8], float)
    return float(abs(g[0] - g[-1]))


# ---------------------------------------------------------------- named steps
class Waypoints:
    """Run named steps in order. Each step is (name, act(obs) -> full action, done(obs) -> bool[, max_steps]). The
    runner exposes step_name / step_names / step_index (what the collector records and --perturb and the failure analysis
    refer to) and moves on when done(obs) is true or after max_steps control steps.

        self.plan = Waypoints([("above", lambda o: ..., lambda o: tu.reached(o, above)),
                               ("lower", lambda o: ..., lambda o: tu.reached(o, at), 60)])
        Program.act(obs) -> self.plan.act(obs);  Program.step_name -> self.plan.step_name;  done() -> self.plan.done()
    """

    def __init__(self, steps: Sequence[tuple]):
        self.steps = [tuple(s) for s in steps]
        self.step_names = [s[0] for s in self.steps]
        self.reset()

    def reset(self) -> None:
        self.i, self.t = 0, 0

    @property
    def step_index(self) -> int:
        return min(self.i, len(self.steps) - 1)

    @property
    def step_name(self) -> str:
        return self.step_names[self.step_index]

    def done(self) -> bool:
        return self.i >= len(self.steps)

    def act(self, obs) -> np.ndarray:
        while self.i < len(self.steps):
            _, act_fn, done_fn, *rest = self.steps[self.i]
            if done_fn(obs) or (rest and self.t >= rest[0]):
                self.i, self.t = self.i + 1, 0
                continue
            self.t += 1
            return np.asarray(act_fn(obs), float)
        return np.asarray(self.steps[-1][1](obs), float)      # finished: keep issuing the last step's command
