"""Instrument a RoboTwin privileged code (task instance) for recording, step names, action noise and perturbations.

Step names. A RoboTwin privileged code (play_once) is a sequence of self.move(...) calls whose arguments come from motion
primitives: grasp_actor, place_actor, move_by_displacement, move_to_pose, close_gripper, open_gripper,
back_to_origin (plus direct together_open_gripper / together_close_gripper / delay calls). Every move() call is one
privileged code step; its name joins the primitives evaluated for it with their arm, e.g. "grasp_actor[left]",
"place_actor[right]", "grasp_actor[left]+back_to_origin[right]". step_index counts move() calls from 0.
A STEP in a perturbation spec matches a step whose full name equals it, or that contains a primitive equal to it
("grasp_actor" or "grasp_actor[left]"); "NAME@k" matches only the k-th such step (1-based), "#i" matches step i.

Perturbations (same semantics as the other benchmarks' collectors):
  STEP:hand_left|hand_right:MM[:DIR[:STEPS]]  push that hand MM mm (DIR side|up|down|any, default side) over STEPS
      recorded control steps (default 10; ramped in and out over 3), as a joint offset J^+ dx on the drive targets
  STEP:hand:MM[:DIR[:STEPS]]  the same push on the ACTING arm: the arm the privileged code commands first after STEP begins
      (resolved per scene; logged as "arm"); a step that commands no arm gets no push (logged with arm null)
  STEP:object:MM[:DIR]                         move the task's manipulated object(s) MM mm once (in hand too)
Action noise: Gaussian joint noise (rad, std SIGMA) added to the executed arm targets, resampled every recorded
step. Recorded commands are always the clean privileged code targets (cmd_action); frames with noise applied are flagged
`noised`, pushed frames `perturbed`, and both take the clean command as their action label (collect.py and
policies/openpi/process_data.py).
"""
from __future__ import annotations

import json
import types
from dataclasses import dataclass

import numpy as np

PRIMITIVES = ("grasp_actor", "place_actor", "move_by_displacement", "move_to_pose", "close_gripper", "open_gripper",
              "back_to_origin")
DIRECT = ("together_open_gripper", "together_close_gripper")
RAMP = 3
# GaP graph privileged code (namer set) move fast, e.g. during `approach`, and their joint drives lag the 10-step push; their
# joint offset is scaled by this gain so the hand moves about MM (8.6/21.1/28.2 mm for 10/20/30, n=5). Scripted
# privileged code reach 100-103% of MM with gain 1.
GRAPH_PUSH_GAIN = 1.1


@dataclass
class Spec:
    step: str
    kind: str          # hand_left | hand_right | object
    mm: float
    dir: str = "side"
    steps: int = 10

    @staticmethod
    def parse(text: str) -> "Spec":
        parts = text.split(":")
        if len(parts) < 3 or parts[1] not in ("hand", "hand_left", "hand_right", "object"):
            raise ValueError(f"perturbation {text!r}: expected STEP:hand|hand_left|hand_right|object:MM[:DIR[:STEPS]]")
        s = Spec(parts[0], parts[1], float(parts[2]))
        if len(parts) > 3 and parts[3]:
            s.dir = parts[3]
        if len(parts) > 4 and parts[4]:
            s.steps = int(parts[4])
        if s.dir not in ("side", "up", "down", "any") or not 0 < s.mm <= 100 or not RAMP <= s.steps <= 200 \
                or (s.kind == "object" and len(parts) > 4):
            raise ValueError(f"perturbation {text!r}: DIR side|up|down|any, 0 < MM <= 100, {RAMP} <= STEPS <= 200, "
                             "no STEPS for object")
        return s

    def matches(self, name: str, index: int, counts: dict) -> bool:
        if self.step.startswith("#"):
            return index == int(self.step[1:])
        base, _, nth = self.step.partition("@")
        comps = name.split("+")
        hit = name == base or base in comps or base in [c.split("[")[0] for c in comps] \
            or base in name.split(".")          # GaP graph privileged code: node id "<subgraph>.<node>", node or subgraph name
        if not hit:
            return False
        return not nth or counts.get(base, 0) == int(nth)


def direction(kind, rng):
    if kind == "up":
        return np.array([0.0, 0.0, 1.0])
    if kind == "down":
        return np.array([0.0, 0.0, -1.0])
    v = rng.normal(size=3)
    if kind == "side":
        v[2] = 0.0
    return v / np.linalg.norm(v)


class Hooks:
    """Attach to a freshly set-up task instance (after setup_demo, before play_once)."""

    def __init__(self, env, specs=(), active=True, action_noise=0.0, rng=None, record=True, cameras=None,
                 namer=None):
        """namer: GaP graph privileged code -- a callable giving the graph node running now; steps are then the graph's
        nodes (a new step starts at the first frame recorded in a different node) instead of move() calls."""
        self.env, self.specs, self.active = env, list(specs), active
        self.namer = namer
        self.noise = float(action_noise)
        self.rng = rng or np.random.default_rng(0)
        self.record = record
        self.cameras = cameras
        self.step_index, self.step_name = -1, "init"
        self.step_names: list[str] = []
        self.counts: dict = {}
        self._pending: list[str] = []
        self.fired: set[int] = set()
        self.running: list[dict] = []
        self.log: list[dict] = []
        self.frames: list[dict] = []
        self.clean = {"left": None, "right": None}
        self.frame_noise = {"left": 0.0, "right": 0.0}
        self.frame_k = 0
        self.n_frames = self.n_noised = self.n_perturbed = 0   # counted also when not recording (code checks)
        self.pending_hand: list = []   # "hand" pushes waiting for the step's first arm command (the acting arm)
        self._install()

    # ------------------------------------------------------------------ wiring
    def _install(self):
        # always wrap the class methods (bound to this instance), never an earlier episode's wrapper
        e = self.env
        for name in PRIMITIVES:
            orig = types.MethodType(getattr(type(e), name), e)

            def wrapped(*a, _orig=orig, _name=name, **k):
                res = _orig(*a, **k)
                arm = res[0] if isinstance(res, tuple) and res else k.get("arm_tag")
                self._pending.append(f"{_name}[{arm}]" if arm is not None else _name)
                return res
            setattr(e, name, wrapped)
        orig_move = types.MethodType(type(e).move, e)

        def move(*a, **k):
            if self.namer is None:
                self._enter("+".join(self._pending) or "move")
            self._pending = []
            return orig_move(*a, **k)
        e.move = move
        for name in DIRECT:
            orig = types.MethodType(getattr(type(e), name), e)

            def direct(*a, _orig=orig, _name=name, **k):
                if self.namer is None:
                    self._enter(_name)
                return _orig(*a, **k)
            setattr(e, name, direct)
        robot = e.robot
        orig_set = types.MethodType(type(robot).set_arm_joints, robot)

        def set_arm_joints(target_position, target_velocity, arm_tag):
            arm = str(arm_tag)
            self.clean[arm] = np.array(target_position, dtype=np.float64)
            if self.pending_hand:   # "hand": push the arm this step commands first
                for s, entry in self.pending_hand:
                    self._push(arm, s, entry)
                self.pending_hand = []
            return orig_set(self._executed(arm), target_velocity, arm_tag)
        robot.set_arm_joints = set_arm_joints
        self._orig_set = orig_set
        e._take_picture = self._frame

    def _enter(self, name):
        self.step_index += 1
        self.step_name = name
        self.step_names.append(name)
        for c in name.split("+"):
            for key in {c, c.split("[")[0]}:
                self.counts[key] = self.counts.get(key, 0) + 1
        if not self.active:
            return
        for i, s in enumerate(self.specs):
            if i not in self.fired and s.matches(name, self.step_index, self.counts):
                self.fired.add(i)
                self._start(s)

    # ------------------------------------------------------------------ perturbations
    def _arm_jacobian(self, arm):
        """World-frame linear Jacobian of the arm's TCP (gripper centre, the point get_*_tcp_pose reports) with respect
        to the arm joints, by finite differences of the articulation's forward kinematics (pinocchio, base frame) mapped
        to the world through the root pose."""
        r = self.env.robot
        ent = r.left_entity if arm == "left" else r.right_entity
        joints = r.left_arm_joints if arm == "left" else r.right_arm_joints
        ee = r.left_ee if arm == "left" else r.right_ee
        model = ent.create_pinocchio_model()
        q = np.asarray(ent.get_qpos(), dtype=np.float64)
        li = ent.get_links().index(ee.get_child_link())
        active = ent.get_active_joints()
        cols = [active.index(j) for j in joints]
        root = ent.get_root_pose().to_transformation_matrix()
        tcp = np.asarray((r.get_left_tcp_pose() if arm == "left" else r.get_right_tcp_pose())[:3], dtype=np.float64)

        def link(qq):
            model.compute_forward_kinematics(qq)
            T = model.get_link_pose(li).to_transformation_matrix()
            return T[:3, 3], T[:3, :3]

        p0, R0 = link(q)
        r_link = R0.T @ (root[:3, :3].T @ (tcp - root[:3, 3]) - p0)      # the TCP in the link's frame (fixed)
        J = np.zeros((3, len(cols)))
        eps = 1e-5
        for k, c in enumerate(cols):
            q1 = q.copy()
            q1[c] += eps
            p1, R1 = link(q1)
            J[:, k] = root[:3, :3] @ ((p1 + R1 @ r_link) - (p0 + R0 @ r_link)) / eps
        return J

    def _start(self, s: Spec):
        dx = direction(s.dir, self.rng) * s.mm / 1000.0
        entry = {"step": s.step, "kind": s.kind, "mm": s.mm, "dir": s.dir, "at_step_index": self.step_index,
                 "at_step_name": self.step_name, "at_frame": len(self.frames),
                 "vector_mm": np.round(dx * 1000.0, 2).tolist()}
        if s.kind == "hand":   # the acting arm, resolved when the step first commands an arm
            entry["vector_m"] = dx.tolist()
            entry["arm"] = None
            self.pending_hand.append((s, entry))
            entry["steps"] = s.steps
        elif s.kind.startswith("hand"):
            self._push(s.kind.split("_")[1], s, entry, dx)
        else:
            import sapien
            moved = []
            for name, actor in self._objects().items():
                ent = actor.actor if hasattr(actor, "actor") else actor
                p = ent.get_pose()
                ent.set_pose(sapien.Pose(np.asarray(p.p) + dx, p.q))
                moved.append(name)
            entry["objects"] = moved
        self.log.append(entry)

    def _push(self, arm, s, entry, dx=None):
        dx = np.asarray(entry.pop("vector_m")) if dx is None else dx
        J = self._arm_jacobian(arm)
        dq = J.T @ np.linalg.solve(J @ J.T + 0.01 ** 2 * np.eye(3), dx)
        if self.namer is not None:
            dq = dq * GRAPH_PUSH_GAIN
        self.running.append({"arm": arm, "dq": dq, "k": 0, "steps": s.steps})
        entry["steps"] = s.steps
        entry["arm"] = arm
        entry["at_frame_start"] = len(self.frames)

    def _objects(self):
        """the task's movable objects: Actor attributes whose entity has a non-kinematic dynamic body"""
        import sapien
        from envs.utils.actor_utils import Actor
        objs = {}
        for k, v in vars(self.env).items():
            if isinstance(v, Actor):
                ent = v.actor if hasattr(v, "actor") else v
                comp = ent.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
                if comp is not None and not comp.kinematic:
                    objs[k] = v
        return objs

    def _offset(self, arm):
        off = None
        for r in self.running:
            if r["arm"] != arm:
                continue
            k, n = r["k"], r["steps"]
            w = min(1.0, (k + 1) / RAMP, (n - k) / RAMP)
            off = w * r["dq"] if off is None else off + w * r["dq"]
        return off

    def _executed(self, arm):
        q = self.clean[arm].copy()
        off = self._offset(arm)
        if off is not None:
            q += off
        if self.noise > 0:
            q += self.frame_noise[arm]
        return q

    def _frame(self):
        """Called by take_dense_action every save_freq sim steps (RoboTwin's own recording points)."""
        e = self.env
        r = e.robot
        if self.namer is not None:
            node = self.namer()
            if self.step_index < 0 or node != self.step_name:
                self._enter(node)
        perturbed = any(x["k"] < x["steps"] for x in self.running)
        noised = bool(self.noise > 0 and any(self.clean[a] is not None for a in ("left", "right")))
        self.n_frames += 1
        self.n_noised += noised
        self.n_perturbed += bool(perturbed)
        if self.record:
            obs = e.get_obs()
            cmd = []
            for arm in ("left", "right"):
                q = self.clean[arm]
                if q is None:
                    q = np.array((r.get_left_arm_jointState() if arm == "left" else r.get_right_arm_jointState())[:-1])
                cmd += list(q) + [r.left_gripper_val if arm == "left" else r.right_gripper_val]
            obs["cmd_action"] = np.array(cmd, dtype=np.float64)
            import rt_common
            obs["sim_state"] = rt_common.get_flat_state(e)
            obs["step_index"] = self.step_index
            obs["perturbed"] = bool(perturbed)
            # noised: action noise was added to the executed targets for this frame (labels = the clean cmd_action)
            obs["noised"] = noised
            if self.cameras is not None:
                obs["observation"] = {c: v for c, v in obs["observation"].items() if c in self.cameras}
            self.frames.append(obs)
        # advance pushes and resample noise once per recorded step
        for x in self.running:
            x["k"] += 1
        self.running = [x for x in self.running if x["k"] < x["steps"]]
        if self.noise > 0:
            for arm in ("left", "right"):
                n = len(r.left_arm_joints if arm == "left" else r.right_arm_joints)
                self.frame_noise[arm] = self.rng.normal(0.0, self.noise, size=n)
        for arm in ("left", "right"):
            if self.clean[arm] is not None and (self.noise > 0 or self._offset(arm) is not None or perturbed):
                self._orig_set(self._executed(arm), np.zeros_like(self.clean[arm]), arm)

    def acted(self) -> bool:
        """a perturbation really acted in this episode: a hand push ran on an arm, or an object was moved"""
        return any(e.get("arm") or e.get("objects") for e in self.log)

    def counts_rec(self) -> dict:
        """frames seen / with action noise applied / pushed (for attempt records, recorded or not)"""
        return {"frames_seen": self.n_frames, "noised_frames": self.n_noised, "perturbed_frames": self.n_perturbed}

    def attrs(self) -> dict:
        return {"perturbations": json.dumps(self.log), "step_names": json.dumps(self.step_names),
                "action_noise": self.noise}
