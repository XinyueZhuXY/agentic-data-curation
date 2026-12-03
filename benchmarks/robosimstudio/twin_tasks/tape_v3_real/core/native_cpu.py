"""Preserve the source MJCF inside RSS/Newton's MuJoCo CPU solver.

The Newton model provides RSS state/handles. The native MjModel is authoritative
for physics and rendering; the unused MuJoCo-Warp mirror is NOT authoritative.
No global patch, library change, robot/object motor, or object pose script.
"""
from pathlib import Path
import mujoco
import numpy as np
import warp as wp
from .initial_posture import arm_start_q
ROOT=Path(__file__).resolve().parent
from .real_control import CommandShaper,init_activation,CFG as RC_CFG
from . import real_arm_a1 as A1
_A1_BY_MODEL={}
_DROOP_BY_MODEL={}
def droop_update(m,d):
    """Top-drawer nose-down droop grows with the opening: pitch spring reference = -drop(open)/L, drop = droop_mm*open/0.2."""
    c=_DROOP_BY_MODEL.get(m._address)
    if c is None:return
    opening=c['opening']-d.qpos[c['slide']];m.qpos_spring[c['pitch']]=-(c['droop']*max(opening,0.)/.2)/c['L']
def _a1_cb(m,d):
    droop_update(m,d)
    a=_A1_BY_MODEL.get(m._address)
    if a is not None and a.data is not None and d._address==a.data._address:a.apply(d,d.time)

def native_model(xml=None):
    return mujoco.MjModel.from_xml_path(str(xml or ROOT/'assets/native_scene.xml'))

def home(model, data, starts=None):
    mujoco.mj_resetData(model,data)
    starts=starts or arm_start_q(None)
    for side in ('left','right'):
        for i in range(1,7):data.qpos[model.joint(f'{side}_joint{i}').qposadr[0]]=starts[side][i-1]
        for i in (7,8):
            data.qpos[model.joint(f'{side}_joint{i}').qposadr[0]]=.0475
    data.ctrl[:]=home_command(model,starts)
    init_activation(model,data)
    mujoco.mj_forward(model,data)

def home_command(model,starts=None):
    ctrl=np.zeros(model.nu,dtype=np.float32);starts=starts or arm_start_q(None)
    for side in ('left','right'):
        for i in range(1,7):ctrl[model.actuator(f'{side}_act{i}').id]=starts[side][i-1]
        ctrl[model.actuator(side+'_gripper').id]=.0475
    return ctrl

def install(pipeline, xml, *, draws=None, settle_seconds=.8):
    solver=pipeline.solver
    assert solver.use_mujoco_cpu and str(pipeline.model.device)=='cpu'
    old=solver.mj_model; model=native_model(xml)
    pipeline.tape_settle_seconds=settle_seconds;pipeline.tape_seed=int((draws or {}).get('seed',0) or 0)
    if mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_JOINT,'drawer_top_drawer_pitch')>=0 and draws:
        bx=draws['groups']['box']
        _DROOP_BY_MODEL[model._address]={'pitch':model.jnt_qposadr[model.joint('drawer_top_drawer_pitch').id],'slide':model.jnt_qposadr[model.joint('drawer_top_drawer_slide').id],
            'opening':bx['opening'],'droop':bx.get('droop_mm',0.)/1000,'L':.238*bx['length']/.25*bx.get('drawer_depth_scale',1.)}
    pipeline.tape_starts=arm_start_q(draws)
    # The uncollapsed full-scene import retains body, joint, DOF and actuator order.
    # Fail loudly if a future importer changes it instead of silently reusing maps.
    for n in ('nbody','njnt','nq','nv','nu'):
        assert getattr(old,n)==getattr(model,n),(n,getattr(old,n),getattr(model,n))
    for kind, count in [(mujoco.mjtObj.mjOBJ_BODY,model.nbody),(mujoco.mjtObj.mjOBJ_JOINT,model.njnt)]:
        for i in range(1 if kind==mujoco.mjtObj.mjOBJ_BODY else 0,count):
            new=mujoco.mj_id2name(model,kind,i); oldname=mujoco.mj_id2name(old,kind,i)
            assert oldname==new or oldname.endswith('_'+new),(i,oldname,new)
    for field in ('jnt_type','jnt_qposadr','jnt_dofadr','actuator_trnid','actuator_trntype'):
        np.testing.assert_array_equal(getattr(old,field),getattr(model,field))
    # The importer exports the RSS ground after the source world geoms.
    # Remove that entry from both directions of the geom/shape transfer map.
    assert old.ngeom == model.ngeom + 1
    # RSS adds its ground and reorders the table's visual meshes before its
    # collider. Transfer maps must follow source geom names, not raw indices.
    import re
    remaining=set(range(old.ngeom));order=[]
    for i in range(model.ngeom):
        name=model.geom(i).name
        found=[j for j in remaining if name and re.fullmatch(re.escape(name)+r'_\d+',old.geom(j).name.rsplit('/',1)[-1])]
        if not found:
            found=[j for j in sorted(remaining) if old.geom_bodyid[j]==model.geom_bodyid[i] and old.geom_type[j]==model.geom_type[i] and not old.geom(j).name.startswith('ground_plane')]
        assert found,(i,name)
        j=found[0];order.append(j);remaining.remove(j)
    assert len(remaining)==1 and old.geom_type[next(iter(remaining))]==mujoco.mjtGeom.mjGEOM_PLANE
    np.testing.assert_array_equal(old.geom_bodyid[order],model.geom_bodyid)
    np.testing.assert_array_equal(old.geom_type[order],model.geom_type)
    solver.mjc_geom_to_newton_shape=wp.array(solver.mjc_geom_to_newton_shape.numpy()[:,order],dtype=wp.int32,device='cpu')
    if solver.newton_shape_to_mjc_geom is not None:
        inverse=np.full(old.ngeom,-1,dtype=np.int32);inverse[order]=np.arange(model.ngeom,dtype=np.int32)
        reverse=solver.newton_shape_to_mjc_geom.numpy();valid=reverse>=0
        reverse[valid]=inverse[reverse[valid]]
        solver.newton_shape_to_mjc_geom=wp.array(reverse,dtype=wp.int32,device='cpu')
    pipeline.tape_import_geom_order=order
    solver.mj_model=model; solver.mj_data=mujoco.MjData(model)
    # No Newton float32 round trip at each period: native data remain authoritative.
    solver.update_data_interval=0
    # CPU block stepping writes state_0 in place, so the GPU loop's even-swap
    # restriction is irrelevant here. Guard the private fast path we rely upon.
    assert pipeline._steps_in_one_call(), 'native preservation requires CPU block stepping'
    pipeline.substeps=25; pipeline.sim_dt=.002
    reset_native(pipeline)
    a1_wrap_step(pipeline)

def reset_native(pipeline):
    solver=pipeline.solver
    home(solver.mj_model,solver.mj_data,getattr(pipeline,"tape_starts",None))
    droop_update(solver.mj_model,solver.mj_data)
    c=_DROOP_BY_MODEL.get(solver.mj_model._address)
    if c:solver.mj_data.qpos[c['pitch']]=solver.mj_model.qpos_spring[c['pitch']];mujoco.mj_forward(solver.mj_model,solver.mj_data)
    use_a1=a1_prepare(pipeline)
    mujoco.mj_forward(solver.mj_model,solver.mj_data)
    settle=getattr(pipeline,'tape_settle_seconds',.8)
    if settle:
        mujoco.mj_step(solver.mj_model,solver.mj_data,round(settle/.002))
        solver.mj_data.time=0.
    pipeline.control.mujoco.ctrl.assign(home_command(solver.mj_model,getattr(pipeline,"tape_starts",None)))
    pipeline.rt_shaper=getattr(pipeline,'rt_shaper',None) or CommandShaper(solver.mj_model)
    pipeline.rt_shaper.reset(home_command(solver.mj_model,getattr(pipeline,"tape_starts",None)))
    if use_a1:a1_start(pipeline,getattr(pipeline,'tape_seed',0))
    sync_native(pipeline)

def sync_native(pipeline):
    s=pipeline.solver
    s._update_newton_state(pipeline.model,pipeline.state_0,s.mj_data,state_prev=pipeline.state_0)
    wp.copy(pipeline.state_1.joint_q,pipeline.state_0.joint_q)
    wp.copy(pipeline.state_1.joint_qd,pipeline.state_0.joint_qd)
    wp.copy(pipeline.state_1.body_q,pipeline.state_0.body_q)
    wp.copy(pipeline.state_1.body_qd,pipeline.state_0.body_qd)
    pipeline.mark_dirty()

def set_command(sim,command):
    sim.pipeline.control.mujoco.ctrl.assign(np.asarray(command,dtype=np.float32))

# --- real A1 arm tracking (real_arm_a1.py), shared by all real-cell tasks (scissor_hang_real imports these) ---
def a1_prepare(pipeline):
    """After home(), before the settle: drop stale targets; first time, make the arm servos stiff/unfiltered."""
    solver=pipeline.solver;_A1_BY_MODEL.pop(solver.mj_model._address,None)
    if RC_CFG.get('arm_model')!='a1':return False
    if not getattr(pipeline,'a1_patched',False):
        P=A1.load_params();A1.patch_model(solver.mj_model,solver.mj_data,**P['actuator_patch']);pipeline.a1_patched=True;pipeline.a1_params=P
        init_activation(solver.mj_model,solver.mj_data)
    return True
def a1_start(pipeline,seed=0):
    """After the shaper reset: per-episode A1 model (seed 0 nominal, else a DR draw); it receives the shaped 20 Hz rows."""
    solver=pipeline.solver;m,d=solver.mj_model,solver.mj_data;P=pipeline.a1_params
    rng=np.random.default_rng(10007+int(seed));side=None if not seed else {s:A1.sample_params(rng,s,P) for s in ('left','right')}
    arms=A1.A1Arms(m,params=P,side_params=side,seed=int(seed)).bind(d);arms.reset(d);pipeline.a1=arms;_A1_BY_MODEL[m._address]=arms
    jb=A1.joint_bias(seed,P)
    for sd_,arm in arms.arms.items():arm.bias=jb[sd_]   # the servo reaches command + calibration bias (true joint)
    pipeline.a1_joint_bias={k:v.tolist() for k,v in jb.items()}
    ids={s:np.array([m.actuator(f'{s}_act{i}').id for i in range(1,7)]) for s in ('left','right')}
    pipeline.rt_shaper.post=lambda out:[arms.set_chunk_row(s,out[ids[s]],None,d.time,d) for s in ('left','right')]
def a1_wrap_step(pipeline):
    """The model writes the arm targets every 2 ms substep through mjcb_control, installed only while this pipeline
    steps (a global MuJoCo callback would also fire inside other models' spec.compile())."""
    if RC_CFG.get('arm_model')!='a1':return
    inner=pipeline.step
    def step_with_a1(*a,**k):
        mujoco.set_mjcb_control(_a1_cb)
        try:return inner(*a,**k)
        finally:mujoco.set_mjcb_control(None)
    pipeline.step=step_with_a1
