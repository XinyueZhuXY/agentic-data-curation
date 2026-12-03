"""Smooth top-down scripted privileged code for ThreePieceAssembly_D1 (v2).

One fixed hand orientation (pointing down), no rotations. Every step is a proportional servo on visible
quantities (hand pose, object poses) and ends on a visible condition. Placement servos the *held piece* xy
onto its target xy. If a lowered piece stalls above its seat (resting on a rim, visible), it is lifted a little
and re-aligned (at most 2 times).
"""
import numpy as np
import program_utils as tu

DOWN = np.array([1.0, 0.0, 0.0, 0.0])          # xyzw, hand pointing down

P = dict(
    p1_grasp_dz=0.030, p2_grasp_dz=0.062, hover_dz=0.06,
    carry1_z=1.06, carry2_z=1.06,
    vmax=0.05, vmid=0.03, vfine=0.015, vseat=0.008, tilt_deg=12.0, tilt_r0=0.66, tilt_r1=0.80,
)
STEPS = ["p1_approach", "p1_descend", "p1_close", "p1_lift", "p1_transport", "p1_lower", "p1_realign",
         "p1_release", "p1_retreat", "p2_approach", "p2_descend", "p2_close", "p2_lift", "p2_transport",
         "p2_lower", "p2_realign", "p2_release", "p2_retreat"]


BASE_XY = np.array([-0.56, 0.0])                # robot base (world xy)


def _tilt(xy):
    """(angle, axis) of the hand tilt a location needs: 0 inside tilt_r0, growing to tilt_deg at tilt_r1; the tilt
    points the fingers outward (wrist inward) so the elbow stays off its straight stop near the reach limit."""
    v = np.asarray(xy[:2], float) - BASE_XY
    r = np.linalg.norm(v)
    th = np.radians(P["tilt_deg"]) * np.clip((r - P["tilt_r0"]) / (P["tilt_r1"] - P["tilt_r0"]), 0.0, 1.0)
    u = v / max(r, 1e-6)
    return th, np.array([u[1], -u[0], 0.0])


def phase_quat(pick_xy, place_xy):
    """one hand orientation for a whole pick-carry-place: the larger tilt of the two locations, so the held piece
    stays level from the pick to the place"""
    a = max(_tilt(pick_xy), _tilt(place_xy), key=lambda x: x[0])
    return DOWN if a[0] <= 0 else tu.rotated(DOWN, a[1] * a[0])


def _p(env, name):
    """world position of a body, straight from the simulator (privileged() does not list base_root)"""
    sim = tu.raw_env(env).sim
    return np.array(sim.data.body_xpos[sim.model.body_name2id(name)], float)


class Program:
    def __init__(self, env):
        self.env = env
        tu.configure(env)
        self.step_names = list(STEPS)
        self.step_object = None

    def _servo(self, obs, target, vmax, gain=1.0, grip=-1.0):
        p, q = tu.eef(obs)
        d = gain * (np.asarray(target, float) - p)
        n = np.linalg.norm(d)
        if n > vmax:
            d *= vmax / n
        rot = 0.5 * tu.rotation_error(q, self.q_des)
        a = tu.arms()[0].to_action(np.concatenate([d, rot]))
        return np.concatenate([np.clip(a, -1, 1), [grip]])

    def reset(self, obs):
        self.name = STEPS[0]
        self.t = 0
        self.prev_g = None
        self.g_still = 0
        self.prev_z = None
        self.z_still = 0
        self.retries = {"p1": 0, "p2": 0}
        self.finished = False
        self.hold_p = None
        self.q_des = DOWN

    @property
    def step_name(self):
        return self.name

    def done(self):
        return self.finished

    def _hold(self, obs, grip):
        if self.hold_p is None:
            self.hold_p = tu.eef(obs)[0].copy()
        return self._servo(obs, self.hold_p, P["vfine"], grip=grip)

    def _goto(self, name):
        self.hold_p = None
        self.name = name
        self.t = 0
        self.g_still = 0
        self.z_still = 0
        self.prev_z = None

    def act(self, obs):
        for _ in range(6):
            a = self._step(obs)
            if isinstance(a, str):
                if a == "END":
                    self.finished = True
                    return np.concatenate([tu.hold(), [-1.0]])
                self._goto(a)
                continue
            self.t += 1
            return a
        return np.concatenate([tu.hold(), [-1.0]])

    def _nxt(self):
        i = STEPS.index(self.name)
        return STEPS[i + 1] if i + 1 < len(STEPS) else "END"

    def _grip_settled(self, obs):
        g = tu.gripper_opening(obs)
        moving = self.prev_g is None or abs(g - self.prev_g) > 2e-4
        self.prev_g = g
        self.g_still = 0 if moving else self.g_still + 1
        return self.g_still >= 2

    def _z_stalled(self, p):
        if self.prev_z is not None and self.prev_z - p[2] < 5e-4 and self.t > 4:
            self.z_still += 1
        else:
            self.z_still = 0
        self.prev_z = p[2]
        return self.z_still >= 3

    def _step(self, obs):
        env, name = self.env, self.name
        p, _ = tu.eef(obs)
        p1, p2, base = _p(env, "piece_1_root"), _p(env, "piece_2_root"), _p(env, "base_root")
        nxt = self._nxt()
        k = name[:2]
        held = p1 if k == "p1" else p2
        dest = base if k == "p1" else p1
        carry = P["carry1_z"] if k == "p1" else P["carry2_z"]
        gdz = P["p1_grasp_dz"] if k == "p1" else P["p2_grasp_dz"]
        seat_z = base[2] + 0.032 if k == "p1" else p1[2] + 0.068      # root height when seated
        stem = name[3:]

        if stem == "approach":
            self.step_object = None
            if self.t == 0:
                self.q_des = phase_quat(held, dest)
            tgt = held + [0, 0, gdz + P["hover_dz"]]
            if np.linalg.norm((tgt - p)[:2]) < 0.006 and abs(tgt[2] - p[2]) < 0.01:
                return nxt
            if np.linalg.norm((tgt - p)[:2]) > 0.04:     # travel high, then come down over the piece
                tgt = np.array([tgt[0], tgt[1], max(tgt[2], min(p[2], carry))])
            return self._servo(obs, tgt, P["vmax"])
        if stem == "descend":
            tgt = held + [0, 0, gdz]
            if p[2] < tgt[2] + 0.003 or self._z_stalled(p):
                return nxt
            v = P["vfine"] if p[2] - tgt[2] < 0.02 else P["vmid"]
            return self._servo(obs, tgt - [0, 0, 0.008], v)          # aim a little past the grasp height
        if stem == "close":
            self.step_object = "piece_1_root" if k == "p1" else "piece_2_root"
            s = self._grip_settled(obs)
            if self.t >= 5 and s:
                return nxt
            return self._hold(obs, 1.0)
        if stem == "lift":
            if p[2] > carry - 0.01:
                return nxt
            return self._servo(obs, [p[0], p[1], carry], P["vmid"] if p[2] < held[2] + 0.06 else P["vmax"], grip=1.0)
        if stem == "transport":
            off = p - held
            e = np.linalg.norm((dest - held)[:2])
            if e < 0.003:
                return nxt
            tgt = np.array([dest[0] + off[0], dest[1] + off[1], carry])
            v = P["vmax"] if e > 0.06 else (P["vmid"] if e > 0.02 else P["vfine"])
            return self._servo(obs, tgt, v, grip=1.0)
        if stem == "lower":
            off = p - held
            h = held[2] - seat_z
            if h < 0.004:
                return name[:3] + "release"
            if self._z_stalled(p):
                if self.retries[k] < 2 and h > 0.008:
                    self.retries[k] += 1
                    return name[:3] + "realign"
                return name[:3] + "release"
            v = P["vfine"] if h > 0.03 else P["vseat"]
            tgt = np.array([dest[0] + off[0], dest[1] + off[1], p[2] - 0.03])
            return self._servo(obs, tgt, v, grip=1.0)
        if stem == "realign":
            off = p - held
            h = held[2] - seat_z
            e = np.linalg.norm((dest - held)[:2])
            if h > 0.03 and e < 0.003:
                return name[:3] + "lower"
            tgt = np.array([dest[0] + off[0], dest[1] + off[1], p[2] + (0.01 if h < 0.03 else 0.0)])
            return self._servo(obs, tgt, P["vfine"], grip=1.0)
        if stem == "release":
            s = self._grip_settled(obs)
            if (self.t >= 4 and s and tu.gripper_opening(obs) > 0.06) or self.t > 20:
                return nxt
            return self._hold(obs, -1.0)
        if stem == "retreat":
            self.step_object = None
            if k == "p1":
                if p[2] > held[2] + 0.13:
                    return nxt
                return self._servo(obs, [p[0], p[1], P["carry2_z"]], P["vmid"])
            if self.t > 15:
                return "END"
            return self._servo(obs, [p[0], p[1], p[2] + 0.05], P["vfine"])
        raise KeyError(name)


def make_program(env):
    return Program(env)
