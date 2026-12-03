"""The inherited cell as a native CPU RSS task, with read-only scored references."""
from pathlib import Path
from dataclasses import replace
import os
HERE=Path(__file__).resolve().parent
os.environ.setdefault('MUJOCO_GL','egl')
os.environ.setdefault('WARP_CACHE_PATH',str(HERE/'core/run/warp_cache'))
import mujoco,numpy as np
import robosimstudio as rss
import robosimstudio_bench as bench
from robosimstudio.specs import StaticSpec,EmbodimentSpec,ArmSpec,GripperSpec
from robosimstudio.robots.registry import register_embodiment,register_gripper
from robosimstudio.assetlib import register_asset
from robosimstudio.domains.rigid import Body
from robosimstudio.scene.handles import EntityHandle,split_shape_flags
from robosimstudio.scene.entity import label_index
from robosimstudio.assetlib.semantics.atom import Property
from robosimstudio.assetlib.semantics.atoms import ArgSpec
from robosimstudio.solvers.motion.gripper import Gripper
from . import randomize
from .core import native_cpu
from .core.dr_checker import TapeChecker
from .cameras import rig

class SourceGripper(Gripper):
    # Both source fingers increase toward OPEN; use measured driver travel.
    @property
    def kind(self):return 'prismatic'

class Context:
    def __init__(self,pipeline,draws):self.pipeline=pipeline;self.draws=draws;self.checker=TapeChecker(pipeline.solver.mj_model,draws)
    def measure(self):
        m=self.pipeline.solver.mj_model;d=self.pipeline.solver.mj_data;v=self.checker.evaluate(d)
        tb=m.body('tape_tape_roll').id;db=m.body('drawer_top_drawer').id
        # cvel is angular then linear velocity; both objects must be at rest.
        speed=float(np.linalg.norm(d.cvel[tb,3:]));spin=float(np.linalg.norm(d.cvel[tb,:3]));drawer_speed=float(np.linalg.norm(d.cvel[db,3:]));drawer_spin=float(np.linalg.norm(d.cvel[db,:3]))
        rest=speed<.01 and spin<.1 and drawer_speed<.005 and drawer_spin<.1
        return {**v,'success':bool(v['success'] and rest),'at_rest':bool(rest),'tape_speed':speed,'tape_spin':spin,'drawer_speed':drawer_speed,'drawer_spin':drawer_spin}

@rss.register_entity('tape_native_cell_v1')
class NativeCell(rss.Entity):
    domain='rigid'
    def build(self,builder,episode):
        self.xml=episode.get('tape_xml');self.draws=episode.get('tape_draws')
        builder.add_mjcf(self.xml,collapse_fixed_joints=False,enable_self_collisions=True,ctrl_direct=True)
    def on_scene_ready(self,pipeline):
        native_cpu.install(pipeline,self.xml,draws=self.draws,settle_seconds=.8)
        self.context=Context(pipeline,self.draws);pipeline.model._tape_context=self.context
        for state in [pipeline.state_0,pipeline.state_1]:state._tape_context=self.context
        # Generic tools set joint_target_q; map robot coordinates into the
        # existing source actuators without changing their servo laws or caps.
        labels=list(pipeline.model.joint_label);starts=pipeline.model.joint_q_start.numpy();coords={}
        for side in ('left','right'):
            for i in range(1,9):coords[f'{side}_joint{i}']=int(starts[label_index(labels,f'{side}_joint{i}')])
        original=pipeline.step
        def step():
            target=pipeline.control.joint_target_q.numpy();m=pipeline.solver.mj_model;ctrl=np.zeros(m.nu,np.float32)
            for side in ('left','right'):
                for i in range(1,7):ctrl[m.actuator(f'{side}_act{i}').id]=target[coords[f'{side}_joint{i}']]
                ctrl[m.actuator(side+'_gripper').id]=target[coords[side+'_joint7']]
            # Real runner command path: speed cap + gripper rate limit (core/real_control.py).
            pipeline.control.mujoco.ctrl.assign(pipeline.rt_shaper(ctrl));original()
        pipeline.step=step
    def reset(self,pipeline,episode,*,world=0):native_cpu.reset_native(pipeline)

@rss.register_entity('tape_native_ref_v1')
class NativeRef(rss.Entity):
    domain='rigid'
    def build(self,builder,episode):pass
    def bind(self,model):
        super().bind(model)
        names={'tape':('tape_tape_roll',),'drawer_box':('drawer_housing','drawer_bottom_drawer','drawer_top_drawer','drawer_top_drawer_droop','drawer_top_drawer_inner'),'top_drawer':('drawer_top_drawer','drawer_top_drawer_droop','drawer_top_drawer_inner')}[self.name]
        self.indices=tuple(label_index(list(model.body_label),n) for n in names)
    def on_scene_ready(self,pipeline):
        if self.name!='tape':return
        for side,old in list(self.embodiment.grippers.items()):
            index=self.embodiment.arms[side]
            grip=SourceGripper(pipeline.model,index.gripper_coords,open_width=index.gripper_open,open_q=index.gripper_open_q,closed_q=index.gripper_closed_q,span=index.gripper_span,width_coords=())
            grip.command=old.command;self.embodiment.grippers[side]=grip
    def handle(self,model):
        shapes=np.flatnonzero(np.isin(model.shape_body.numpy(),self.indices)).astype(np.int32);visual,collision=split_shape_flags(model,shapes);j=-1
        joint={'tape':'tape_tape_free','top_drawer':'drawer_top_drawer_slide'}.get(self.name)
        if joint:j=int(model.joint_q_start.numpy()[label_index(list(model.joint_label),joint)])
        return EntityHandle(name=self.name,body=self.indices[0],bodies=self.indices,coord_start=j,shapes=shapes,visual_shapes=visual,collision_shapes=collision,static=self.name=='drawer_box',category=getattr(self.spec,'category',''))

HAND=register_gripper(GripperSpec(name='tape_source_hand_v1',finger_names=('{arm}_joint7',),follower_names=('{arm}_joint8',),finger_open_q=(.0475,),finger_closed_q=(0.,),open_width=.0475,tcp_offset=(0,0,-.1347),tcp_offset_rot=(1,0,0,0),close_axis=(0,1,0),approach_axis=(0,0,1),finger_bodies=(('{arm}_tip_left',),('{arm}_tip_right',)),actuation=None))
ROBOT=register_embodiment(EmbodimentSpec(name='tape_source_yam_v1',asset=None,urdf='',collapse_fixed_joints=False,gravcomp_restate=False,cross_arm_collisions=False,arms=tuple(ArmSpec(name=s,joint_names=tuple(f'{s}_joint{i}' for i in range(1,7)),ee_body_name=s+'_link6',gripper=HAND.name,home_q=(0.,)*6,home_gripper_q=(.0475,)) for s in ('left','right')),arm_actuation=None,gripper_actuation=None,honour_roll=True))
register_asset(Body.from_spec(StaticSpec(name='cell',entity='tape_native_cell_v1',visible=True),name='tape_native_cell'))
for name,record in [('tape','tape_ring_ref'),('drawer_box','tape_box_ref'),('top_drawer','tape_top_drawer_ref')]:
    register_asset(Body.from_spec(rss.body(name=name,asset='',entity='tape_native_ref_v1'),name=record))
# The public spec is even for RSS's constructor; native_cpu.install asserts
# CPU block stepping and selects exactly 25 × .002 s, preserving 20 Hz.
bench.register_arrangement('tape_cpu@v1',replace(rss.MUJOCO_500HZ,control_hz=20.,substeps=26,backends=(('*',rss.backend('mujoco',skip_visual_only_geoms=False,update_data_interval=0)),)))
bench.register_camera_rig('tape_policy@v1',rig())
bench.register_sampler('tape_realistic',randomize.sample)

class TapeTaskComplete(Property):
    name='tape_task_complete'
    summary='Tape fully inside drawn top drawer, within 4 mm of closed, tape speed <10 mm/s and spin <0.1 rad/s, drawer speed <5 mm/s.'
    args=(ArgSpec(name='tape',reads='handle'),ArgSpec(name='drawer_box',reads='handle'))
    returns=('value','inside','at_rest','opening_mm','tape_speed','tape_spin','drawer_speed','drawer_spin')
    reads_scene=True
    provenance='Tape twin native drawn-geometry checker with explicit native rest thresholds; .task holds it for 0.5 s.'
@TapeTaskComplete.implement(kinds=('',''),substrates=('rigid','rigid'),summary='Read-only native MuJoCo measurements, no object actuation.')
def _complete(snapshot,tape,drawer_box):
    v=snapshot.entities['cell'].context.measure()
    return {'value':float(v['success']),**{k:float(v[k]) for k in TapeTaskComplete.returns if k!='value'}}

from robosimstudio.solvers.render import RENDERERS,backend_class
from . import rendering
previous=RENDERERS.get('gl','robosimstudio.solvers.render.gl.RendererGL')
if previous!=__package__+'.rendering.NativeOrGL':rendering.FALLBACK_RENDERER=backend_class(previous)
RENDERERS['gl']=__package__+'.rendering.NativeOrGL'
