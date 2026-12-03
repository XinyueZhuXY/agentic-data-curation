"""Task-local native GL adapter; policy RGB effects and exact metric depth/K/T."""
import numpy as np,mujoco
from robosimstudio.core.render.base import RendererBase
from robosimstudio.solvers.render.gl import RendererGL
from .core.visual_dr import augment,CAMERAS
FALLBACK_RENDERER=RendererGL

class _RestyleView:
    """The harness's generic GL restyle is inapplicable to native light rigs.

    Isolate its unconditional light[0] writes (nominal has zero explicit lights)
    from the authoritative renderer. Other model queries remain ordinary reads.
    """
    def __init__(self,m):
        self._model=m;self.light_dir=np.zeros((max(1,m.nlight),3));self.light_diffuse=np.zeros((max(1,m.nlight),3))
    def __getattr__(self,name):return getattr(self._model,name)

class NativeOrGL(RendererBase):
    name='gl';devices=('cpu','cuda');supported_channels=('rgb','depth','seg');wants=RendererGL.wants;retargets=True;warms_up=False
    @classmethod
    def look_kwargs(cls,look):return RendererGL.look_kwargs(look)
    def __new__(cls,model,cameras,**kwargs):
        if not hasattr(model,'_tape_context'):return FALLBACK_RENDERER(model,cameras,**kwargs)
        return super().__new__(cls)
    def __init__(self,model,cameras,*,channels=None,shape_labels=None,**kwargs):
        super().__init__(cameras,channels=channels);self.model=model;self.context=None;self.shape_labels=shape_labels or {};self.renderers={};self._use(model._tape_context)
    def _use(self,context):
        if context is self.context:return
        self.close();self.context=context;self.native=context.pipeline.solver.mj_model;self.mj_model=_RestyleView(self.native)
    def render(self,state):
        self._use(getattr(state,'_tape_context',self.context));p=self.context.pipeline;d=p.solver.mj_data;out={};option=mujoco.MjvOption();option.sitegroup[:]=0
        for spec in self.cameras:
            if hasattr(spec,'bind_episode'):spec.bind_episode(self.context)
            key=(spec.name,spec.width,spec.height)
            if key not in self.renderers:self.renderers[key]=mujoco.Renderer(self.native,spec.height,spec.width)
            r=self.renderers[key];wanted=self.channels[spec.name];camera=spec.name
            if camera not in CAMERAS:
                T=spec.pose_on_body(state.body_q.numpy());direction=T[:3,2];camera=mujoco.MjvCamera();camera.type=mujoco.mjtCamera.mjCAMERA_FREE;camera.lookat=T[:3,3]+direction*.5;camera.distance=.5;camera.azimuth=np.degrees(np.arctan2(direction[1],direction[0]));camera.elevation=np.degrees(np.arcsin(-direction[2]))
            r.disable_depth_rendering();r.disable_segmentation_rendering();r.update_scene(d,camera=camera,scene_option=option);frame={}
            if 'rgb' in wanted:
                raw=r.render().copy();frame['rgb']=augment(raw,self.context.draws,spec.name,int(p.step_count)) if spec.name in CAMERAS else raw;frame['rgb_raw']=raw   # rgb_raw: the clean frame privileged code perceives
            if 'depth' in wanted:
                r.enable_depth_rendering();depth=r.render().copy().astype(np.float32);r.disable_depth_rendering();depth[~np.isfinite(depth)|(depth>=self.native.vis.map.zfar*self.native.stat.extent*.999)]=0;frame['depth']=depth
            if 'seg' in wanted:
                r.enable_segmentation_rendering();seg=r.render().copy();r.disable_segmentation_rendering();g=seg[:,:,0];labels=np.zeros(g.shape,np.int32);mapping=p.solver.mjc_geom_to_newton_shape.numpy()[0]
                for gi,shape in enumerate(mapping):labels[g==gi]=self.shape_labels.get(int(shape),0)
                frame['seg']=labels
            out[spec.name]=frame
        return out
    def close(self):
        for r in self.renderers.values():r.close()
        self.renderers.clear()
