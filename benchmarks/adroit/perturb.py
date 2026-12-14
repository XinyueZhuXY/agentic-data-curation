"""--action-noise and --perturb (benchmarks/robosuite_common/perturb.py) for the 28 absolute joint targets of Adroit.

Noise: N(0, SIGMA) on all 28 numbers, in action units (a fraction of each actuator's half range). A hand push moves the palm
MM mm by an offset of the four arm joint targets, ramped in and then held for the push's STEPS control steps. The task has no
movable object, so object pushes are refused. The recorded action stays the privileged code's command."""
from __future__ import annotations

import json

import mujoco
import numpy as np

from benchmarks.robosuite_common.perturb import RAMP, direction

N_ARM = 4
LOOP_GAIN = 3.0   # the connector's closed loop on the measured joints resists a target offset 3 : 1


class Perturber:
    def __init__(self, env, specs, active, rng, noise=0.0):
        if any(s.kind == "object" for s in specs):
            raise SystemExit("--perturb STEP:object: this task has no movable object (use STEP:hand:MM)")
        self.env, self.specs, self.active, self.rng, self.noise = env, list(specs), bool(active), rng, float(noise)
        self.waiting, self.pending, self.running, self.log = list(specs), [], [], []

    def step_started(self, name, aliases=(), object_name=None):
        if self.active:
            self.pending += [s for s in self.waiting if s.matches(name, aliases)]
            self.waiting = [s for s in self.waiting if s not in self.pending]

    def execute(self, action, raw_env, t):
        """(executed action, pushed this step)"""
        a = np.array(action, dtype=np.float64)
        for s in self.pending:
            dx = direction(s.dir, self.rng) * s.mm / 1000.0
            offset = self._arm_offset(dx)
            self.running.append([offset * min(1.0, (k + 1) / RAMP) for k in range(s.steps)])
            self.log.append({"step_name": s.step, "kind": s.kind, "mm": s.mm, "dir": s.dir, "t": t, "steps": s.steps,
                             "vector_mm": np.round(dx * 1000.0, 2).tolist()})
        self.pending = []
        pushed = bool(self.running)
        for offsets in self.running:
            a[:N_ARM] += offsets.pop(0)
        self.running = [o for o in self.running if o]
        if self.noise > 0:
            a += self.noise * self.rng.normal(size=a.shape)
        return np.clip(a, -1.0, 1.0), pushed

    def _arm_offset(self, dx):
        """Offset of the arm's four targets (action units) that displaces the palm by the world vector dx."""
        m, d = self.env.handles()
        J = np.zeros((3, m.nv))
        mujoco.mj_jacSite(m, d, J, None, m.site("S_grasp").id)
        J = J[:, :N_ARM]
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(3), dx)
        q_per_ctrl = m.actuator_gainprm[:N_ARM, 0] / -m.actuator_biasprm[:N_ARM, 1]   # the servos' resting position
        return LOOP_GAIN * dq / q_per_ctrl / self.env.gym.act_rng[:N_ARM]

    def attrs(self) -> str:
        return json.dumps(self.log)
