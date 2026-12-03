"""insert_plate_real: the shared real YAM cell (tape_v3_real: embodiment, physics arrangement, camera rig, native renderer,
command path) with this task's cell entity, object references and success property."""
from pathlib import Path
import os
HERE=Path(__file__).resolve().parent
os.environ.setdefault('MUJOCO_GL','egl')
os.environ.setdefault('WARP_CACHE_PATH',str(HERE/'core/run/warp_cache'))
import numpy as np
import robosimstudio as rss
import robosimstudio_bench as bench
from robosimstudio.domains.rigid import Body
from robosimstudio.assetlib import register_asset
from robosimstudio.specs import StaticSpec
from robosimstudio.scene.handles import EntityHandle,split_shape_flags
from robosimstudio.scene.entity import label_index
from robosimstudio.assetlib.semantics.atom import Property
from robosimstudio.assetlib.semantics.atoms import ArgSpec
from .core.shared import native_cpu
from .core.checker import InsertChecker
from . import randomize
try:
    from ..tape_v3_real import staging as tape  # shared: tape_source_yam_v1, tape_cpu@v1, tape_policy@v1, native renderer
except (ImportError,ValueError):
    import tape_v3_real.staging as tape

class Context:
    """Duck-types tape_v3_real's context (pipeline, draws) so its native renderer applies the same camera/image effects."""
    def __init__(self,pipeline,draws):self.pipeline=pipeline;self.draws=draws;self.checker=InsertChecker(pipeline.solver.mj_model,draws)
    def measure(self):return self.checker.evaluate(self.pipeline.solver.mj_data)

@rss.register_entity('insert_native_cell_v1')
class NativeCell(rss.Entity):
    domain='rigid'
    def build(self,builder,episode):
        self.xml=episode.get('insert_xml');self.draws=episode.get('insert_draws')
        builder.add_mjcf(self.xml,collapse_fixed_joints=False,enable_self_collisions=True,ctrl_direct=True)
    def on_scene_ready(self,pipeline):
        native_cpu.install(pipeline,self.xml,draws=self.draws,settle_seconds=.8)
        self.context=Context(pipeline,self.draws);pipeline.model._tape_context=self.context
        for state in [pipeline.state_0,pipeline.state_1]:state._tape_context=self.context
        labels=list(pipeline.model.joint_label);starts=pipeline.model.joint_q_start.numpy();coords={}
        for side in ('left','right'):
            for i in range(1,9):coords[f'{side}_joint{i}']=int(starts[label_index(labels,f'{side}_joint{i}')])
        original=pipeline.step
        def step():
            target=pipeline.control.joint_target_q.numpy();m=pipeline.solver.mj_model;ctrl=np.zeros(m.nu,np.float32)
            for side in ('left','right'):
                for i in range(1,7):ctrl[m.actuator(f'{side}_act{i}').id]=target[coords[f'{side}_joint{i}']]
                ctrl[m.actuator(side+'_gripper').id]=target[coords[side+'_joint7']]
            pipeline.control.mujoco.ctrl.assign(pipeline.rt_shaper(ctrl));original()   # shared real command path
        pipeline.step=step
    def reset(self,pipeline,episode,*,world=0):native_cpu.reset_native(pipeline)

@rss.register_entity('insert_native_ref_v1')
class NativeRef(rss.Entity):
    domain='rigid'
    def build(self,builder,episode):pass
    def bind(self,model):
        super().bind(model)
        names={'plate':('insert_plate',),'holder':('insert_holder',),'boxes':('insert_boxes','insert_boxes_top')}[self.name]
        self.indices=tuple(label_index(list(model.body_label),n) for n in names)
    def on_scene_ready(self,pipeline):
        if self.name!='plate':return
        for side,old in list(self.embodiment.grippers.items()):
            index=self.embodiment.arms[side]
            grip=tape.SourceGripper(pipeline.model,index.gripper_coords,open_width=index.gripper_open,open_q=index.gripper_open_q,closed_q=index.gripper_closed_q,span=index.gripper_span,width_coords=())
            grip.command=old.command;self.embodiment.grippers[side]=grip
    def handle(self,model):
        shapes=np.flatnonzero(np.isin(model.shape_body.numpy(),self.indices)).astype(np.int32);visual,collision=split_shape_flags(model,shapes);j=-1
        joint={'plate':'insert_plate_free'}.get(self.name)
        if joint:j=int(model.joint_q_start.numpy()[label_index(list(model.joint_label),joint)])
        return EntityHandle(name=self.name,body=self.indices[0],bodies=self.indices,coord_start=j,shapes=shapes,visual_shapes=visual,collision_shapes=collision,static=self.name in ('boxes','holder'),category=getattr(self.spec,'category',''))

register_asset(Body.from_spec(StaticSpec(name='cell',entity='insert_native_cell_v1',visible=True),name='insert_native_cell'))
for name,record in [('plate','insert_plate_ref'),('holder','insert_holder_ref'),('boxes','insert_boxes_ref')]:
    register_asset(Body.from_spec(rss.body(name=name,asset='',entity='insert_native_ref_v1'),name=record))
bench.register_sampler('insert_realistic',randomize.sample)

class PlateInserted(Property):
    name='plate_inserted'
    summary='Cork plate standing in the dish rack (disc within 35 deg of vertical, across the rails, rim within 30 mm of the rail tops, touching the rack, not the boxes or a hand) and at rest.'
    args=(ArgSpec(name='plate',reads='handle'),ArgSpec(name='holder',reads='handle'))
    returns=('value','inside','at_rest','vertical_dev_deg','across_deg','low_rim_above_rails_m','plate_speed','plate_spin')
    reads_scene=True
    provenance='insert_plate_real native drawn-geometry checker (core/checker.py); .task holds it for 0.5 s.'
@PlateInserted.implement(kinds=('',''),substrates=('rigid','rigid'),summary='Read-only native MuJoCo measurements, no object actuation.')
def _complete(snapshot,plate,holder):
    v=snapshot.entities['cell'].context.measure()
    return {'value':float(v['success']),**{k:float(v[k]) for k in PlateInserted.returns if k!='value'}}
