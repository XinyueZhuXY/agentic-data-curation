"""Real YAM command path, reproduced in the twin (shared by the real-cell tasks).

What the real runner does to every 20 Hz policy target before the motors see it
(the real cell's ACT runner and its environment step):
  1. joint speed cap: per arm, all six joints scaled together so no joint moves more than
     max_joint_vel_rad_s * 0.05 s in one control step (3.0 rad/s in every real ACT run);
  2. gripper rate limit: the commanded opening moves at most max_gripper_rate_per_s strokes/s;
  3. linear interpolation of the 20 Hz targets at 100 Hz.
(1) and (2) are applied here, on the command, with the real formulas. (3) and the identified
plant lag are applied inside MuJoCo by first-order activation dynamics on the position actuators
(arm_filter_timeconst_s / gripper_filter_timeconst_s in real_control.json, fitted by replaying the
real steps.jsonl commands and comparing with the measured joints).
Actions, gains and force caps are otherwise the source robot's.
"""
import json
from pathlib import Path
import numpy as np
CFG=json.loads(Path(__file__).with_name('real_control.json').read_text())
STROKE=.0475

class CommandShaper:
    def __init__(self,model,cfg=None):
        self.cfg=dict(CFG,**(cfg or {}))
        self.arm={s:np.array([model.actuator(f'{s}_act{i}').id for i in range(1,7)]) for s in ('left','right')}
        self.grip={s:model.actuator(s+'_gripper').id for s in ('left','right')}
        self.lo=model.actuator_ctrlrange[:,0].copy();self.hi=model.actuator_ctrlrange[:,1].copy();self.prev=None;self.post=None
    def reset(self,ctrl):self.prev=np.clip(np.asarray(ctrl,float),self.lo,self.hi)
    def __call__(self,ctrl):
        target=np.clip(np.asarray(ctrl,float),self.lo,self.hi)
        if self.prev is None:self.prev=target.copy()
        out=target.copy();dt=self.cfg['control_dt']
        step=self.cfg['max_joint_vel_rad_s']*dt;gstep=self.cfg['max_gripper_rate_per_s']*dt*STROKE
        for s in ('left','right'):
            a=self.arm[s];delta=target[a]-self.prev[a];worst=float(np.max(np.abs(delta)))
            if worst>step:delta=delta*(step/worst)
            out[a]=self.prev[a]+delta
            g=self.grip[s];out[g]=self.prev[g]+np.clip(target[g]-self.prev[g],-gstep,gstep)
        self.prev=out.copy()
        if self.post is not None:self.post(out)   # e.g. the A1 arm model receives the shaped 20 Hz rows
        return out.astype(np.float32)

def init_activation(model,data):
    """Filtered position actuators start settled on their current control (no jump after mj_resetData)."""
    for i in range(model.nu):
        if model.actuator_actadr[i]>=0:data.act[model.actuator_actadr[i]]=data.ctrl[i]
