"""Scripted Square privileged code (s4: s3 + carry hands over at 4 mm / 4 deg + azimuth-aware joint7 window + deeper grasp against the table stop): smooth, converging, observation-driven.

Every decision uses only what the policy observes (hand pose, gripper qpos, nut pose in obs['object']).
Steps: approach -> descend -> close -> lift -> carry -> lower  (+ regrasp branch after a miss / drop).
Placement: nut yaw 180 deg (handle toward the robot), the only placement the arm reaches comfortably.
"""
import numpy as np
import program_utils as tu

PEG = np.array([0.23, 0.10])
HANDLE = 0.060          # grasp point along the nut's +x (handle bar spans ~0.03..0.08)
GRASP_DZ = -0.003       # grip-site target at the grasp: the fingers stop on the table at about -0.001 (a physical stop),
                        # so the pads cover the whole 2 cm handle and a high arrival still overlaps it
CLOSE_DZ = 0.002        # close once the grip site is this low (above the nut centre)
HOVER_DZ = 0.10         # approach height above the nut
CARRY_Z = 0.995         # nut centre while carried over the peg (peg top 0.95)
PEG_TOP = 0.95 + 0.01   # nut centre when its underside is level with the peg top
LOWER_Z = 0.835         # nut centre target while lowering (success < 0.87)
# feasible hand-yaw window from joint7's limits: joint7 ~= 0.77 - yaw + azimuth(hand about the base) (rad);
# keeping |joint7| <= 2.7 gives yaw in [az - 110.6, az + 198.8] deg
YAW_LO, YAW_HI = -110.6, 198.8
BASE_XY = np.array([-0.56, 0.0])


def azimuth(xy):
    d = np.asarray(xy[:2], float) - BASE_XY
    return np.degrees(np.arctan2(d[1], d[0]))
Q0 = np.array([1.0, 0.0, 0.0, 0.0])   # hand pointing down, yaw 0 (xyzw)

STEPS = ["approach", "descend", "close", "lift", "carry", "lower", "release_retry", "regrasp_up"]


def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def yaw_of(q):
    x, y, z, w = q
    return np.degrees(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def in_window(a, az=0.0):
    """the representation of angle a (deg) inside the feasible window at hand azimuth az (closest to it if none)"""
    lo, hi = YAW_LO + az, YAW_HI + az
    best = None
    for k in (-360.0, 0.0, 360.0):
        v = wrap(a) + k
        if lo <= v <= hi:
            return v
        d = min(abs(v - lo), abs(v - hi))
        if best is None or d < best[0]:
            best = (d, v)
    return float(np.clip(best[1], lo, hi))


def hand_quat(psi):
    return tu.quat_mul(tu.axis_angle_to_quat([0, 0, np.radians(psi)]), Q0)


class Program:
    step_names = STEPS
    step_object = "SquareNut"

    def __init__(self, env):
        self.env = env
        tu.configure(env)

    def reset(self, obs):
        self.step_name = "approach"
        self.t = 0
        self.prev_open = None
        self.grasp_psi = None
        self.c = None
        self.n_close = 0
        self.attempts = 0

    # ------------------------------------------------------------ observations
    def nut(self, obs):
        o = obs["object"]
        return np.asarray(o[7:10], float), np.asarray(o[10:14], float)

    def hand(self, obs):
        return np.asarray(obs["robot0_eef_pos"], float), np.asarray(obs["robot0_eef_quat"], float)

    def hand_yaw(self, obs):
        return in_window(yaw_of(self.hand(obs)[1]), azimuth(self.hand(obs)[0]))

    def opening(self, obs):
        return tu.gripper_opening(obs)

    # ------------------------------------------------------------ commands
    def cmd(self, obs, pos_target, psi_target, grip, vmax=0.5, k=1.0, rmax=0.6):
        p, q = self.hand(obs)
        d = np.zeros(6)
        dp = k * (np.asarray(pos_target) - p)
        a_pos = dp / 0.05
        n = np.max(np.abs(a_pos))
        if n > vmax:
            a_pos *= vmax / n
        # orientation: keep the hand pointing down, turn the yaw inside the feasible window
        psi = self.hand_yaw(obs)
        dyaw = np.radians(psi_target - psi)
        qt = hand_quat(psi)                       # down-pointing with the current yaw
        tilt = tu.rotation_error(q, qt)          # roll/pitch correction
        rot = tilt + np.array([0, 0, dyaw])
        a_rot = rot / 0.5
        m = np.max(np.abs(a_rot))
        if m > rmax:
            a_rot *= rmax / m
        return np.concatenate([a_pos, a_rot, [grip]])

    def plan_grasp(self, obs):
        """choose the jaw side (c = 0 or 180) that minimises the total wrist turn"""
        npos, nq = self.nut(obs)
        th = yaw_of(nq)
        psi0 = self.hand_yaw(obs)
        best = None
        for c in (0.0, 180.0):
            ag, ap = azimuth(self.handle_pos(obs)), azimuth(PEG - np.array([0.06, 0.0]))
            g = in_window(th - c, ag)
            pl = in_window(180.0 - c, ap)
            cost = abs(g - psi0) + abs(pl - g)
            # a heading the wrist cannot reach (clipped by the window) is ruled out
            cost += 1000.0 * (abs(wrap(g - (th - c))) > 0.5) + 1000.0 * (abs(wrap(pl - (180.0 - c))) > 0.5)
            if best is None or cost < best[0]:
                best = (cost, c, g, pl)
        _, self.c, self.grasp_psi, self.place_psi = best

    def handle_pos(self, obs):
        npos, nq = self.nut(obs)
        th = np.radians(yaw_of(nq))
        return npos + HANDLE * np.array([np.cos(th), np.sin(th), 0.0])

    def grasp_psi_now(self, obs):
        _, nq = self.nut(obs)
        return in_window(yaw_of(nq) - self.c, azimuth(self.handle_pos(obs))) if self.c is not None else self.grasp_psi

    # ------------------------------------------------------------ main
    def act(self, obs):
        self.t += 1
        p, q = self.hand(obs)
        npos, nq = self.nut(obs)
        op = self.opening(obs)
        s = self.step_name

        if s == "approach":
            if self.grasp_psi is None:
                self.plan_grasp(obs)
            h = self.handle_pos(obs)
            tgt = np.array([h[0], h[1], npos[2] + GRASP_DZ + HOVER_DZ])
            psi_t = self.grasp_psi_now(obs)
            if np.linalg.norm(tgt[:2] - p[:2]) < 0.008 and abs(tgt[2] - p[2]) < 0.02 \
                    and abs(psi_t - self.hand_yaw(obs)) < 4.0:
                self.step_name = "descend"
                return self.act_again(obs)
            return self.cmd(obs, tgt, psi_t, -1.0, vmax=0.6)

        if s == "descend":
            h = self.handle_pos(obs)
            tgt = np.array([h[0], h[1], npos[2] + GRASP_DZ])
            if p[2] - npos[2] < CLOSE_DZ:
                self.step_name = "close"
                self.prev_open = None
                self.n_close = 0
                return self.act_again(obs)
            return self.cmd(obs, tgt, self.grasp_psi_now(obs), -1.0, vmax=0.4)

        if s == "close":
            self.n_close += 1
            settled = self.prev_open is not None and abs(op - self.prev_open) < 0.0005 and self.n_close >= 6 and op < 0.06
            self.prev_open = op
            if settled:
                if op < 0.01:                  # closed on nothing: a visible miss
                    self.step_name = "regrasp_up"
                    return self.act_again(obs)
                self.step_name = "lift"
                self.lift_xy = p[:2].copy()
                return self.act_again(obs)
            return self.cmd(obs, p, self.hand_yaw(obs), 1.0, vmax=0.0)

        if s == "lift":
            if op < 0.01 or (p[2] - npos[2] > 0.05):      # lost it
                self.step_name = "regrasp_up"
                return self.act_again(obs)
            if npos[2] > 0.90:
                self.step_name = "carry"
                return self.act_again(obs)
            tgt = np.array([self.lift_xy[0], self.lift_xy[1], p[2] + 0.08])
            return self.cmd(obs, tgt, self.hand_yaw(obs), 1.0, vmax=0.5)

        if s in ("carry", "lower"):
            if op < 0.01 or np.linalg.norm(p - npos) > 0.12 or npos[2] < 0.86 and s == "carry":
                self.step_name = "regrasp_up"
                return self.act_again(obs)
            # hand target from the wanted nut position, with the hand-nut offset as it is now
            off = p - npos
            psi_t = self.place_psi
            # the offset turns with the hand: predict it at the target yaw
            dpsi = np.radians(psi_t - self.hand_yaw(obs))
            c, sn = np.cos(dpsi), np.sin(dpsi)
            off_t = np.array([c * off[0] - sn * off[1], sn * off[0] + c * off[1], off[2]])
            nut_yaw_err = abs(wrap(yaw_of(nq) - 180.0))
            xy_err = np.linalg.norm(npos[:2] - PEG)
            if s == "carry":
                nut_t = np.array([PEG[0], PEG[1], CARRY_Z])
                if xy_err < 0.004 and nut_yaw_err < 4.0 and abs(npos[2] - CARRY_Z) < 0.015:
                    self.step_name = "lower"
                    return self.act_again(obs)
                return self.cmd(obs, nut_t + off_t, psi_t, 1.0, vmax=0.5)
            # funnel: near the peg top, descend only while the ring is centred and square on the peg
            z_t = LOWER_Z
            if npos[2] > PEG_TOP + 0.002 and (xy_err > 0.005 or nut_yaw_err > 5.0):
                z_t = max(npos[2], PEG_TOP + 0.03) if npos[2] < PEG_TOP + 0.03 else npos[2]
            nut_t = np.array([PEG[0], PEG[1], z_t])
            return self.cmd(obs, nut_t + off_t, psi_t, 1.0, vmax=0.5)

        if s == "regrasp_up":
            # open and rise above the nut, then plan a fresh grasp
            tgt = np.array([p[0], p[1], max(npos[2] + GRASP_DZ + HOVER_DZ, p[2])])
            if op > 0.07 and p[2] > npos[2] + 0.06:
                self.attempts += 1
                self.grasp_psi = None
                self.step_name = "approach"
                return self.act_again(obs)
            return self.cmd(obs, tgt, self.hand_yaw(obs), -1.0, vmax=0.4)

        return np.zeros(7)

    def act_again(self, obs):
        self.depth = getattr(self, "depth", 0) + 1
        try:
            if self.depth > 5:
                return np.concatenate([tu.hold(), [1.0 if self.step_name in ("lift", "carry", "lower") else -1.0]])
            return self.act(obs)
        finally:
            self.depth -= 1


def make_program(env):
    return Program(env)
