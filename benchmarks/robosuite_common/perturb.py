"""Noise injection and state disturbances for robosuite-family collection (collect.py), the same semantics on every benchmark:

  --perturb STEP:hand:MM[:DIR[:STEPS]]   when the privileged code first enters step STEP, push the hand MM mm in
                                         direction DIR (side = random horizontal [default], up, down, any) over
                                         STEPS control steps (default 10, ramped in/out over 3 steps)
  --perturb STEP:object:MM[:DIR]         move the step's object MM mm once (in the hand too, if held)
  --perturb STEP:hand_left|hand_right:.. bimanual tasks (robot1 = left, robot0 = right, robosuite TwoArm*)
  --perturb-share P                      share of episodes perturbed (default 1)
  --action-noise SIGMA                   execute clean + N(0, SIGMA) on the 6 pose dims of each arm (clipped
                                         to [-1, 1]); the recorded action stays the clean privileged code command.
                                         Arms commanded by absolute target poses get the same noise in metres and
                                         radians (1 = 5 cm / 0.5 rad), and a hand push is added to their target

Hand push on OSC_POSE delta control (robosuite: MimicGen, robomimic, LIBERO; Perturber(track=True)): during the
push's STEPS control steps the position command along the push direction u is replaced by a closed loop on the
measured hand position: the hand goes to p0 + drift(k) + MM*path(k) along u (p0: its position when the push starts;
drift: where the unpushed hand would go along u, modelled as the OSC (kp 150, critical damping) holding the privileged code's
command and the hand's velocity at the push's start; path: the ramped increments' cumulative sum, reaching 1 RAMP
steps before the end and held), while the privileged code keeps control across u. Measured against unpushed runs
of the same seeds (5 each; MimicGen Coffee, robomimic Square, LIBERO-10): the hand is displaced by MM +-15% at the
push's last step, unless the privileged code is itself accelerating or braking along u at that moment (e.g. an `up` push as a
fast descent starts: the unpushed path is then not known in advance). The privileged code's
following commands are computed from the displaced hand, so the demo shows the recovery. (Before: open-loop
increments w_k * MM / sum(w) / 0.05 added to the command, which a closed-loop privileged code cancelled at once: 2-4.5 mm
for 20.) Other users of Perturber (track=False, e.g. ManiSkill with its own POS_SCALE) keep the open-loop
increments.
Object push: the body named by the step's object (scripted privileged code: step_object; GaP graph: gap_program.json
step_objects; MimicGen generator: the subtask's object_ref) or, if the privileged code names none, the free body nearest to
the hand.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

RAMP = 3
POS_SCALE = 0.05  # metres per unit of OSC_POSE position action (controller output_max)
ABSOLUTE_SCALE = np.array([POS_SCALE] * 3 + [0.5] * 3)   # m, rad per unit: the same noise for absolute target poses
TRACK_GAIN = 2.0   # track mode: the OSC closes about half of a goal offset per control step (measured)
HANDS = {"hand": 0, "hand_right": 0, "hand_left": 1}


@dataclass
class Spec:
    step: str
    kind: str          # hand | hand_left | hand_right | object
    mm: float
    dir: str = "side"
    steps: int = 10

    @staticmethod
    def parse(text: str) -> "Spec":
        parts = text.split(":")
        if len(parts) < 3 or parts[1] not in (*HANDS, "object"):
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

    def matches(self, step_name: str, aliases=()) -> bool:
        names = (step_name, *aliases)
        return any(n == self.step or n.endswith("." + self.step) for n in names if n)


def direction(kind: str, rng: np.random.Generator) -> np.ndarray:
    if kind == "up":
        return np.array([0.0, 0.0, 1.0])
    if kind == "down":
        return np.array([0.0, 0.0, -1.0])
    v = rng.normal(size=3)
    if kind == "side":
        v[2] = 0.0
    return v / np.linalg.norm(v)


def _weights(n):
    return np.array([min(1.0, (k + 1) / RAMP, (n - k) / RAMP) for k in range(n)])


def _path(n):
    """Fraction of the push reached after each of its n steps (track mode): the ramped increments' cumulative sum over
    the first n - RAMP steps, then held, so the hand has arrived (not still moving) at MM by the last step."""
    w = _weights(max(1, n - RAMP))
    return np.concatenate([np.cumsum(w) / w.sum(), np.ones(n - len(w))])[:, None]


def _osc_drift(v0: float, a0: float, n: int, kp: float = 150.0, control_hz: float = 20.0, sim_hz: float = 500.0):
    """Where the hand would be along u after each of n control steps without the push (track mode): robosuite's
    OSC_POSE delta control (kp, critical damping) holding the privileged code's command a0 (action units) from velocity v0
    (m per control step): each control step sets the goal a0 * POS_SCALE ahead of the hand, the hand follows
    x'' = kp (goal - x) - kd x' at the simulation rate."""
    kd, dt, sub = 2.0 * np.sqrt(kp), 1.0 / sim_hz, int(round(sim_hz / control_hz))
    x, v, out = 0.0, v0 * control_hz, []
    for _ in range(n):
        g = x + a0 * POS_SCALE
        for _ in range(sub):
            v += (kp * (g - x) - kd * v) * dt
            x += v * dt
        out.append(x)
    return np.array(out)


def action_layout(raw_env, adim: int):
    """[(start, absolute)] per arm: the 6 pose numbers of the arm start at action[start] and are an OSC_POSE delta, or
    (absolute) a target pose in metres and radians.

    7 numbers per arm (OSC_POSE delta, gripper) unless the robot's controller says otherwise: whole-body inverse
    kinematics takes two absolute targets, right then left; a mobile base puts the arm's delta where its controller
    splits the action; two robots with dexterous hands have more than 7 numbers each."""
    robots = list(getattr(raw_env, "robots", []) or [])
    controllers = [getattr(r, "composite_controller", None) for r in robots]
    if any("IK" in type(c).__name__ for c in controllers):
        return [(0, True), (6, True)]
    if _on_mobile_base(raw_env):
        return [(int(controllers[0]._action_split_indexes["right"][0]), False)]
    stride = adim // len(robots) if len(robots) > 1 else 7
    return [(stride * i, False) for i in range(max(1, adim // stride))]


def _on_mobile_base(raw_env) -> bool:
    robots = list(getattr(raw_env, "robots", []) or [])
    return bool(robots) and "MobileBase" in type(getattr(robots[0], "composite_controller", None)).__name__


def command_frame(raw_env):
    """Rotation of the frame an arm's OSC_POSE delta is expressed in: the world, or the arm's base on a mobile robot."""
    if not _on_mobile_base(raw_env):
        return np.eye(3)
    sim = raw_env.sim
    return np.array(sim.data.site_xmat[sim.model.site_name2id("robot0_right_center")]).reshape(3, 3)


def eef_pos(raw_env, arm: int = 0) -> np.ndarray:
    """World position of arm's end-effector site in a robosuite env (1.4: one robot per arm, eef_site_id an int;
    1.5: eef_site_id a dict per arm)."""
    robots = raw_env.robots
    r = robots[min(arm, len(robots) - 1)]
    sid = r.eef_site_id
    if isinstance(sid, dict):
        sid = sid["left" if (len(robots) == 1 and arm == 1) else "right"] if "right" in sid else next(iter(sid.values()))
    return np.array(raw_env.sim.data.site_xpos[sid], dtype=np.float64)


class Perturber:
    """One episode. Call step_started(name, aliases, object_name) whenever the privileged code's step changes,
    then execute(action, raw_env, t) right before env.step to get the executed action."""

    def __init__(self, specs, active: bool, rng: np.random.Generator, action_noise: float = 0.0, track: bool = False):
        self.specs, self.active, self.rng, self.noise = list(specs), bool(active), rng, float(action_noise)
        # track (robosuite OSC_POSE delta control: MimicGen, robomimic, LIBERO; see push_command): the hand is moved
        # along the push direction in closed loop on its measured position, so it is displaced by MM at the push's
        # last step whatever the privileged code commands (open-loop increments moved it 2-4.5 mm for 20 mm)
        self.track = bool(track)
        self.fired: set[int] = set()
        self.last_pos: dict = {}
        self.last_vel: dict = {}
        self.pending: list[tuple[Spec, str | None]] = []
        self.running: list[dict] = []
        self.log: list[dict] = []

    def step_started(self, name: str, aliases=(), object_name: str | None = None) -> None:
        if not self.active:
            return
        for i, s in enumerate(self.specs):
            if i not in self.fired and s.matches(name, aliases):
                self.fired.add(i)
                self.pending.append((s, object_name))

    def execute(self, action, raw_env, t: int):
        """Return (executed_action, perturbed_this_step)."""
        a = np.array(action, dtype=np.float64)
        layout = action_layout(raw_env, a.shape[0])
        arms = len(layout)
        for s, obj in self.pending:
            dx = direction(s.dir, self.rng) * s.mm / 1000.0
            entry = {"step_name": s.step, "kind": s.kind, "mm": s.mm, "dir": s.dir, "t": t,
                     "vector_mm": np.round(dx * 1000.0, 2).tolist()}
            if s.kind in HANDS:
                arm = min(HANDS[s.kind], arms - 1)
                w = _weights(s.steps)
                run = {"arm": arm, "per": [wk * dx / w.sum() / POS_SCALE for wk in w], "k": 0}
                if self.track and not layout[arm][1]:
                    p0 = eef_pos(raw_env, arm)
                    run.update(u=dx / np.linalg.norm(dx), p0=p0, v0=self.last_vel.get(arm, np.zeros(3)), path=_path(s.steps) * dx)
                self.running.append(run)
                entry.update(steps=s.steps, arm=arm)
            else:
                entry["object"] = obj
                entry["moved"] = move_object(raw_env, obj, dx)
            self.log.append(entry)
        self.pending = []
        if self.track and self.active:   # the hand's velocity per control step, for the drift a push keeps
            for arm in range(arms):
                p = eef_pos(raw_env, arm)
                if arm in self.last_pos:
                    self.last_vel[arm] = p - self.last_pos[arm]
                self.last_pos[arm] = p
        pushed = bool(self.running)
        for r in self.running:
            start, absolute = layout[r["arm"]]
            sl = slice(start, start + 3)
            if absolute:   # a target in metres: the push's path so far is added to it
                a[sl] += np.sum(r["per"][: r["k"] + 1], axis=0) * POS_SCALE
            elif "u" in r:   # along u: the hand goes to p0 + its unpushed path + the push's path; across u: the privileged code's
                k, u = r["k"], r["u"]
                uc = command_frame(raw_env).T @ u   # u in the command's frame
                if k == 0:   # the unpushed hand's path along u: the privileged code's command at the push's start, held
                    r["drift"] = _osc_drift(float(r["v0"] @ u), float(np.clip(a[sl] @ uc, -1.0, 1.0)), len(r["path"]))
                goal = r["p0"] + r["drift"][k] * u + r["path"][k]
                along = TRACK_GAIN * float((goal - eef_pos(raw_env, r["arm"])) @ u) / POS_SCALE
                a[sl] += (along - float(a[sl] @ uc)) * uc
            else:
                a[sl] += command_frame(raw_env).T @ r["per"][r["k"]]
            r["k"] += 1
        self.running = [r for r in self.running if r["k"] < len(r["per"])]
        if self.noise > 0:
            for start, absolute in layout:
                n = self.noise * self.rng.normal(size=6)
                a[start: start + 6] += n * ABSOLUTE_SCALE if absolute else n
        for start, absolute in layout:
            if not absolute:
                a[start: start + 6] = np.clip(a[start: start + 6], -1.0, 1.0)
        return a, pushed

    def attrs(self) -> str:
        return json.dumps(self.log)


def move_object(raw_env, name: str | None, dx) -> str | None:
    """Shift the free joint of the body whose name best matches `name` by dx. Returns the joint moved.
    Without a name (privileged code that names no object for the step: no step_object / gap_program.json step_objects
    entry), the fallback is the free body nearest to the hand (robot 0's end-effector), i.e. the object the
    privileged code is working on."""
    sim = raw_env.sim
    m = sim.model
    free = [j for j in range(m.njnt) if int(m.jnt_type[j]) == 0]   # mjJNT_FREE
    best = None
    if name:
        key = name.lower().replace("_", "")
        for j in free:
            body = m.body_id2name(int(m.jnt_bodyid[j])) or ""
            jn = m.joint_id2name(j) or ""
            if key in body.lower().replace("_", "") or key in jn.lower().replace("_", ""):
                best = j
                break
    elif free:
        try:
            hand = eef_pos(raw_env, 0)
            best = min(free, key=lambda j: float(np.linalg.norm(sim.data.qpos[int(m.jnt_qposadr[j]):int(m.jnt_qposadr[j]) + 3] - hand)))
        except Exception:  # noqa: BLE001  (an env without robots: nothing to fall back on)
            best = None
    if best is None:
        return None
    qa, va = int(m.jnt_qposadr[best]), int(m.jnt_dofadr[best])
    sim.data.qpos[qa:qa + 3] += dx
    sim.data.qvel[va:va + 6] = 0.0
    sim.forward()
    return m.joint_id2name(best)


def episodes_line(pok: int, pn: int, missed: int = 0) -> str:
    """The `perturbed episodes completed P/Q` line every benchmark's collect.py prints, collects and code checks,
    always (0/0 without --perturb): Q = episodes in which a perturbation acted (a hand push ran or an object was
    moved), P = those of them that succeeded; episodes drawn for a perturbation whose step never came are not in Q
    and are reported after it."""
    return (f"perturbed episodes completed {pok}/{pn}"
            + (f"; {missed} episodes chosen for a perturbation never reached its step (not a step of their "
               f"demonstrator?), so they were not perturbed" if missed else ""))


def add_args(p):
    p.add_argument("--action-noise", type=float, default=0.0)
    p.add_argument("--perturb", action="append", default=[], metavar="SPEC")
    p.add_argument("--perturb-share", type=float, default=1.0)


def add_check_args(p):
    """Privileged code-check options shared by every benchmark (ctl.py passes them): --seeds A,B,.. runs exactly those scene
    seeds; --record K --record-out FILE writes every failed episode (the first 50) and the first K episodes as
    data/ep_<seed> to FILE (for `fx video --check` / `fx fetch check`)."""
    p.add_argument("--seeds", default="", help="privileged code check on exactly these scene seeds (A,B,..)")
    p.add_argument("--record", type=int, default=0, help="privileged code check: record failed episodes and the first K")
    p.add_argument("--record-out", default="", help="where --record writes (default: OUT)")


def check_kwargs(a, out=None) -> dict:
    seeds = [int(x) for x in str(a.seeds or "").split(",") if x.strip()]
    if any(2_000_000 <= s < 2_000_500 for s in seeds):
        raise SystemExit("seeds 2,000,000-2,000,499 are the hidden held-out scenes")
    rec = int(a.record or 0)
    return {"seeds": seeds or None, "record": rec,
            "record_out": (a.record_out or out) if (rec or a.record_out) else None}


def parse_specs(args):
    return [Spec.parse(t) for t in args.perturb]
