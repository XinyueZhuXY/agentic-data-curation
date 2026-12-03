"""Real YAM arm tracking under the real robot's adaptive A1 controller, as a reduced model for the MuJoCo twin.

Scope: NOT a port of the A1 servo and NOT a system identification. A quick
behavioural model of what the real arms do under A1, in the right ballpark:
    ~30 ms delay, ~5 mm moving error, ~1-2 mm residual once the delay is removed, ~1-2 mm landing error that settles
    within ~1 s, occasional overshoot after fast stops (larger on the right arm).

Model, per arm, in joint space (the scene's joints = i2rt joint space):
  r(t)      the 20 Hz command rows (already speed-capped by CommandShaper) linearly interpolated, each row reached one
            control period after it was given (= the real env's 100 Hz interpolation);
  r_d(t)    r(t - delay)                                                   (A1 with preview: ~30 ms)
  y(t)      first-order lag of r_d with time constant ``lag_tau``          (residual path error after the delay)
  + o(t)    a stop offset, started at every stop of the command (row k moved, row k+1 = row k):
              landing: -u * land_mm  (falls short along the approach), decays to land_floor_mm with land_tau;
              overshoot: +u * over_k * max(0, d - over_d0_mm)  (d = tip distance commanded in the 0.3 s before the stop),
                         decays with over_tau;
            u = the approach direction in joint space, scaled with the grasp-site Jacobian so the offsets are in mm
            at the fingertip.
  + jitter  optional small target noise (jitter_mrad; the stiff servo filters it, effect ~0.01 mrad).
  The target is written every substep to the arm position actuators' ctrl. Those actuators must first be turned into
  stiff, unfiltered servos with patch_model() (in memory), or with the same change in the XML (see patch_model). The
  parameters were set with the patched actuators (params['actuator_patch']) and the scene's own gravcomp,
  frictionloss and armature. Total delay = ~30 ms with delay=0 (period interpolation + servo).

Use (per 20 Hz step of 25 x 2 ms substeps):
    P = load_params()
    patch_model(model, data, **P['actuator_patch'])   # once, after the model is built and data is at home
    arms = A1Arms(model, params=P).bind(data)         # once
    arms.reset(data)                                  # after every home()/reset (holds the current pose, clears state)
    # each control step, AFTER CommandShaper (and instead of letting the shaped ctrl reach the arm actuators):
    for side in ('left', 'right'): arms.set_chunk_row(side, shaped_ctrl[arm_ids[side]], preview_or_None, data.time)
    for each substep: arms.apply(data, data.time); mujoco.mj_step(model, data)
``apply`` overwrites data.ctrl of {side}_act1..6 only; grippers are untouched. ``preview`` is accepted for API
compatibility and ignored (its effect, the delay drop from ~90 to ~30 ms, is in ``delay``).
Domain randomisation: ``sample_params(rng, side)`` draws from params['dr'] (uniform ranges around the nominal).
"""
from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
PARAMS = HERE / "a1_params.json"
KEYS = ("delay", "lag_tau", "land_mm", "land_floor_mm", "land_tau", "over_k", "over_d0_mm", "over_tau")


def load_params(path=PARAMS):
    return json.loads(Path(path).read_text())


def sample_params(rng, side, params=None):
    """One draw of ``side``'s model parameters from params['dr'][key] = [lo, hi] (nominal where no range is given)."""
    p = params or load_params()
    out = dict(p[side])
    for k, (lo, hi) in p.get("dr", {}).get(side, {}).items():
        out[k] = float(rng.uniform(lo, hi))
    return out


class _Arm:
    def __init__(self, model, side, prm, period, seed=0):
        self.m, self.side, self.p, self.period = model, side, dict(prm), period
        self.rng = np.random.default_rng(seed)
        self.act = np.array([model.actuator(f"{side}_act{i}").id for i in range(1, 7)])
        self.dof = np.array([model.jnt_dofadr[model.joint(f"{side}_joint{i}").id] for i in range(1, 7)])
        self.qadr = np.array([model.jnt_qposadr[model.joint(f"{side}_joint{i}").id] for i in range(1, 7)])
        self.site = model.site(f"{side}_grasp_site").id
        self.bias = np.zeros(6)
        self._jac = np.zeros((3, model.nv))

    def reset(self, data):
        q = data.qpos[self.qadr].copy()
        self.rows = [(float(data.time) - 1.0, q.copy()), (float(data.time), q.copy())]   # (t given, q)
        self.y = q.copy()
        self.events = []          # (t_start, offset vector u_mm [rad per mm], land_mm, over_mm)
        self.t_last = float(data.time)
        self.noise = np.zeros(6)

    def ref(self, t):
        """r(t): row k given at t_k is reached at t_k + period, linearly from row k-1."""
        rows = self.rows
        for k in range(len(rows) - 1, 0, -1):
            tk = rows[k][0]
            if t >= tk:
                s = min(1.0, (t - tk) / self.period)
                return rows[k - 1][1] + s * (rows[k][1] - rows[k - 1][1])
        return rows[0][1].copy()

    def set_row(self, data, q, t):
        q = np.asarray(q, float)[:6].copy()
        prev = self.rows[-1][1]
        moved_before = np.max(np.abs(prev - self.rows[-2][1])) > 1e-6
        moving_now = np.max(np.abs(q - prev)) > 1e-6
        self.rows.append((float(t), q))
        if len(self.rows) > 40:
            self.rows = self.rows[-40:]
        if moved_before and not moving_now:            # the command stopped at row ``prev``
            back = self.ref(t - 0.3)
            dq = prev - back
            if np.linalg.norm(dq) > 1e-6:
                mujoco.mj_jacSite(self.m, data, self._jac, None, self.site)
                J = self._jac[:, self.dof]
                tip_mm = float(np.linalg.norm(J @ dq)) * 1000.0
                if tip_mm > 0.2:
                    u = dq / tip_mm                       # joint direction giving 1 mm at the tip
                    p = self.p
                    over = p["over_k"] * max(0.0, tip_mm - p["over_d0_mm"])
                    land = p["land_mm"] * min(1.0, tip_mm / 5.0) * float(np.clip(self.rng.lognormal(0.0, 0.5), 0.2, 2.5))   # per-move spread
                    self.events.append((float(t) + self.period + p["delay"], u, land, over))
                    self.events = self.events[-4:]

    def offset(self, t):
        p, o = self.p, np.zeros(6)
        keep = []
        for (t0, u, land, over) in self.events:
            if t < t0:
                keep.append((t0, u, land, over))
                continue
            s = t - t0
            fl = min(land, p["land_floor_mm"])
            lm = fl + (land - fl) * np.exp(-s / p["land_tau"])
            om = over * np.exp(-s / p["over_tau"])
            o += u * (om - lm)
            keep.append((t0, u, land, over))
        self.events = keep
        return o

    def target(self, t):
        p = self.p
        rd = self.ref(t - p["delay"])
        dt = max(0.0, t - self.t_last)
        self.t_last = t
        a = 1.0 - np.exp(-dt / max(p["lag_tau"], 1e-4))
        self.y = self.y + a * (rd - self.y)
        sig = p.get("jitter_mrad", 0.0) * 1e-3
        if sig > 0 and dt > 0:                         # small servo jitter (real hold vibration ~0.1-0.3 mrad rms)
            tj = p.get("jitter_tau", 0.01)
            self.noise += -self.noise * (dt / tj) + sig * np.sqrt(2 * dt / tj) * self.rng.standard_normal(6)
        return self.y + self.offset(t) + self.noise + self.bias


def patch_model(model, data=None, kp=(400, 400, 400, 150, 50, 50), zeta=0.8, tau_max=(27, 27, 27, 7, 7, 7),
                sides=("left", "right")):
    """In-memory version of the XML change (see README): the arm position actuators lose their 25 ms filter (dynprm ->
    1e-4 s, i.e. pass-through) and become stiff, well-damped servos of the target this module writes, so the model's
    delay / lag / offsets, not the native kp-80 servo, set the tracking. kv per joint = 2 zeta sqrt(kp M_jj) from the
    mass-matrix diagonal at ``data`` (home pose when None). Torque caps -> the motors' (27 / 7 N m)."""
    d = data if data is not None else mujoco.MjData(model)
    if data is None:
        mujoco.mj_forward(model, d)
    M = np.zeros((model.nv, model.nv))
    try:
        mujoco.mj_fullM(model, d, M)                  # mujoco >= 3.4 signature (m, d, dst)
    except TypeError:
        mujoco.mj_fullM(model, M, d.qM)               # older (m, dst, qM)
    out = {}
    for s in sides:
        for i in range(6):
            a = model.actuator(f"{s}_act{i + 1}").id
            j = model.joint(f"{s}_joint{i + 1}").id
            dof = model.jnt_dofadr[j]
            kv = 2 * zeta * np.sqrt(kp[i] * M[dof, dof])
            model.actuator_dynprm[a, 0] = 1e-4
            model.actuator_gainprm[a, 0] = kp[i]
            model.actuator_biasprm[a, :3] = (0.0, -kp[i], -kv)
            model.actuator_forcerange[a] = (-tau_max[i], tau_max[i])
            model.jnt_actfrcrange[j] = (-tau_max[i], tau_max[i])
            out[f"{s}_act{i + 1}"] = (float(kp[i]), round(float(kv), 3))
    return out


class A1Arms:
    """Both arms' A1 tracking model. ``params``: dict as a1_params.json ({'left': {...}, 'right': {...}, 'dr': ...});
    per-side overrides (e.g. a DR draw from ``sample_params``) via ``side_params={'left': {...}}``."""

    def __init__(self, model, sides=("left", "right"), params=None, side_params=None, period=0.05, seed=0):
        p = params or load_params()
        sp = side_params or {}
        self.model = model
        self.arms = {s: _Arm(model, s, {**p[s], **sp.get(s, {})}, period, seed + i) for i, s in enumerate(sides)}
        self.lo = model.actuator_ctrlrange[:, 0].copy()
        self.hi = model.actuator_ctrlrange[:, 1].copy()

    def reset(self, data):
        mujoco.mj_kinematics(self.model, data)
        for a in self.arms.values():
            a.reset(data)

    def set_chunk_row(self, side, q_cmd_6, preview_q_6_or_None=None, t=None, data=None):
        """Once per 20 Hz control step, with the speed-capped arm command. ``data`` (the MjData) is needed for the stop
        offset's Jacobian; pass it the first time or set ``self.data``."""
        d = data if data is not None else self.data
        self.arms[side].set_row(d, q_cmd_6, d.time if t is None else t)

    def apply(self, data, t=None):
        t = data.time if t is None else t
        for a in self.arms.values():
            data.ctrl[a.act] = np.clip(a.target(t), self.lo[a.act], self.hi[a.act])

    def bind(self, data):
        self.data = data
        return self


def joint_bias(seed, params=None):
    """Per-episode joint calibration bias (rad), true joint = reported joint + bias; seed 0 -> zero."""
    p = params or load_params()
    if not seed:
        return {s: np.zeros(6) for s in ("left", "right")}
    r = np.random.default_rng([int(seed), 0xB1A5])
    return {s: np.radians(r.uniform(-1, 1, 6) * p.get("joint_bias_deg", {}).get(s, 0.0)) for s in ("left", "right")}
