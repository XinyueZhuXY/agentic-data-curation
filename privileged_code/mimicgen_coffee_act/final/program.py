"""Scripted privileged code for Coffee_D1: smooth proportional moves, every switch on a visible condition."""
import numpy as np
from scipy.spatial.transform import Rotation as R
import program_utils as tu

POD, HOLDER = "coffee_pod_main", "coffee_machine_pod_holder_root"
YAW_OFF = np.radians(65.0)
GRASP_YAW_MIN = np.radians(-70.0)
YAW_MODE = "cont"          # "cont": hand yaw = holder yaw - 65 deg always; "base": the base privileged code's two modes
GRASP_DZ = 0.015           # hand (grip site) above pod body origin at grasp
TRANSIT_DZ = 0.12          # hand above holder root while carrying
HOVER_DZ = 0.08
INSERT_DZ = 0.05
RETREAT_DZ = 0.155
LID_BEHIND_Z = 0.11
ARC_R, ARC_D, ARC_LEAD, ARC_END = 0.078, 0.02, 0.35, np.radians(12)
LID = [(-0.14, 0.155), (-0.14, LID_BEHIND_Z), (-0.005, 0.112), (0.025, 0.06)]
HINGE = (-0.0456, 0.0425)   # lid hinge in the holder frame (y, z), axis along holder x


def down_quat(yaw):
    return (R.from_euler("z", yaw) * R.from_quat([1.0, 0.0, 0.0, 0.0])).as_quat()


class Program:
    def __init__(self, env):
        self.env = env
        tu.configure(env)
        steps = [
            ("approach", self.a_approach, self.d_approach, 90),
            ("descend", self.a_descend, self.d_descend, 60),
            ("close", self.a_close, self.d_close, 20),
            ("lift", self.a_lift, self.d_lift, 60),
            ("transport", self.a_transport, self.d_transport, 90),
            ("align", self.a_align, self.d_align, 60),
            ("insert", self.a_insert, self.d_insert, 40),
            ("release", self.a_release, self.d_release, 20),
            ("retreat", self.a_retreat, self.d_retreat, 50),
            ("lid_over", self.lid(0, True), self.lid_done(0, 0.01), 60),
            ("lid_behind", self.lid(1, True), self.lid_done(1, 0.006), 40),
            ("lid_arc", self.a_arc, self.d_arc, 120),
            ("lid_press", self.a_press, lambda o: False, 60),
        ]
        self.plan = tu.Waypoints(steps)
        self.step_names = self.plan.step_names
        self.step_object = None

    # ------------------------------------------------------------ scene
    def reset(self, obs):
        self.plan.reset()
        hp, hq = tu.object_pose(self.env, HOLDER)
        self.hol = hp
        self.hy = R.from_quat(hq).as_euler("xyz")[2]
        if YAW_MODE == "cont":
            yaw = self.hy - YAW_OFF
        else:
            yaw = self.hy - YAW_OFF if self.hy >= 0 else self.hy + YAW_OFF
        # grasp yaw clipped so joint 7 stays clear of its limit over the pod (the pod is a cylinder held on its
        # axis); the full insertion yaw is reached while carrying, where the arm's base joint leaves room
        self.q_ins = down_quat(yaw)
        self.q_grasp = down_quat(max(yaw, GRASP_YAW_MIN))
        self.q = self.q_grasp
        self.t_close = 0
        self.prev_open = None

    def pod(self):
        return tu.object_pose(self.env, POD)[0]

    @property
    def step_name(self):
        return self.plan.step_name

    @property
    def step_index(self):
        return self.plan.step_index

    def done(self):
        return self.plan.done()

    def act(self, obs):
        a = self.plan.act(obs)
        return np.clip(a, -1, 1)

    # ------------------------------------------------------------ helpers
    def mv(self, obs, target, grip, gain=1.0, cap=1.0):
        return tu.action((tu.move_to(obs, target, self.q, gain=gain, max_step=cap), grip))

    def at(self, obs, target, tol, rot_tol=np.radians(4)):
        return tu.reached(obs, target, tol, self.q, rot_tol)

    def hand(self, obs):
        return tu.eef(obs)[0]

    # grasp
    def t_approach(self):
        return self.pod() + np.array([0, 0, 0.10])

    def a_approach(self, o):
        return self.mv(o, self.t_approach(), -1)

    def d_approach(self, o):
        return self.at(o, self.t_approach(), 0.008)

    def t_descend(self):
        return self.pod() + np.array([0, 0, GRASP_DZ])

    def a_descend(self, o):
        return self.mv(o, self.t_descend(), -1)

    def d_descend(self, o):
        e = self.t_descend() - self.hand(o)
        return np.hypot(e[0], e[1]) < 0.0015 and abs(e[2]) < 0.003

    def a_close(self, o):
        return tu.action((tu.hold(), 1.0))

    def d_close(self, o):
        w = tu.gripper_opening(o)
        stop = self.prev_open is not None and abs(self.prev_open - w) < 0.0005 and w < 0.06
        self.prev_open = w
        return stop

    def t_lift(self, o):
        h = self.hand(o)
        return np.array([h[0], h[1], self.hol[2] + TRANSIT_DZ])

    def a_lift(self, o):
        self.q = self.q_ins
        h = self.hand(o)
        return self.mv(o, np.array([h[0], h[1], self.hol[2] + TRANSIT_DZ]), 1)

    def d_lift(self, o):
        return self.hand(o)[2] > self.hol[2] + TRANSIT_DZ - 0.03

    def pod_target(self, o, dz):
        """hand target that puts the held pod's axis on the holder's axis, hand dz above the holder root"""
        h = self.hand(o)
        off = self.pod()[:2] - h[:2]
        t = np.array([self.hol[0] - off[0], self.hol[1] - off[1], self.hol[2] + dz])
        return t

    def a_transport(self, o):
        return self.mv(o, self.pod_target(o, TRANSIT_DZ), 1)

    def d_transport(self, o):
        return self.at(o, self.pod_target(o, TRANSIT_DZ), 0.008)

    def a_align(self, o):
        return self.mv(o, self.pod_target(o, HOVER_DZ), 1)

    def d_align(self, o):
        e = self.pod_target(o, HOVER_DZ) - self.hand(o)
        return np.hypot(e[0], e[1]) < 0.001 and abs(e[2]) < 0.004

    def a_insert(self, o):
        return self.mv(o, self.pod_target(o, INSERT_DZ), 1)

    def d_insert(self, o):
        e = self.pod_target(o, INSERT_DZ) - self.hand(o)
        return abs(e[2]) < 0.003

    def a_release(self, o):
        return tu.action((tu.hold(), -1.0))

    def d_release(self, o):
        return tu.gripper_opening(o) > 0.07

    def t_retreat(self, o):
        return np.array([self.hol[0], self.hol[1], self.hol[2] + RETREAT_DZ])

    def a_retreat(self, o):
        return self.mv(o, self.t_retreat(o), -1)

    def d_retreat(self, o):
        return self.at(o, self.t_retreat(o), 0.01)

    def t_lid(self, i):
        y, z = LID[i]
        c, s = np.cos(self.hy), np.sin(self.hy)
        return self.hol + np.array([-s * y, c * y, z])

    def to_world(self, y, z):
        c, s = np.cos(self.hy), np.sin(self.hy)
        return self.hol + np.array([-s * y, c * y, z])

    def hand_yz(self, o):
        d = self.hand(o) - self.hol
        c, s = np.cos(self.hy), np.sin(self.hy)
        return np.array([-s * d[0] + c * d[1], d[2]])

    def hand_theta(self, o):
        y, z = self.hand_yz(o)
        return np.arctan2(z - HINGE[1], y - HINGE[0])

    def arc_point(self, th):
        y = HINGE[0] + ARC_R * np.cos(th) - ARC_D * np.sin(th)
        z = HINGE[1] + ARC_R * np.sin(th) + ARC_D * np.cos(th)
        return self.to_world(y, z)

    def a_arc(self, o):
        th = max(self.hand_theta(o) - ARC_LEAD, ARC_END)
        return self.mv(o, self.arc_point(th), 1)

    def d_arc(self, o):
        return self.hand_theta(o) < ARC_END + np.radians(6)

    def a_press(self, o):
        return self.mv(o, self.arc_point(ARC_END - np.radians(10)), 1)

    def lid(self, i, closed):
        return lambda o: self.mv(o, self.t_lid(i), 1 if closed else -1)

    def lid_done(self, i, tol):
        return lambda o: self.at(o, self.t_lid(i), tol)


def _unused():
    pass


def make_program(env):
    return Program(env)
