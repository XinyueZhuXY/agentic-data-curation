"""K/T bound to the same episode-native cameras used to render RGB-D."""
from dataclasses import dataclass,field
import numpy as np
import mujoco
from robosimstudio.core.cameras import CameraSpec
from robosimstudio.core.math import transform_matrix
from .core.randomize import BASE
CAMERAS=('zed_left','left_wrist','right_wrist')
SIZES={'zed_left':(640,360),'left_wrist':(640,400),'right_wrist':(640,480)}
def local_matrix(m,name):
    i=m.camera(name).id;R=np.zeros(9);mujoco.mju_quat2Mat(R,m.cam_quat[i]);T=np.eye(4);T[:3,:3]=R.reshape(3,3)@np.diag([1,-1,-1]);T[:3,3]=m.cam_pos[i];return T
def intrinsics(m,name,size):
    i=m.camera(name).id;w,h=m.cam_resolution[i];fx,fy,px,py=m.cam_intrinsic[i];sx,sy=size[0]/w,size[1]/h;cx=w/2-px-.5;cy=h/2-py-.5
    return np.array([[fx*sx,0,(cx+.5)*sx-.5],[0,fy*sy,(cy+.5)*sy-.5],[0,0,1.]])
@dataclass(frozen=True,kw_only=True)
class EpisodeCamera(CameraSpec):
    binding:list=field(default_factory=list,init=False,compare=False,repr=False)
    def bind_episode(self,context):self.binding[:]=[context]
    @property
    def intrinsics(self):
        if not self.binding:return super().intrinsics
        return intrinsics(self.binding[0].pipeline.solver.mj_model,self.name,(self.width,self.height))
    def pose_on_body(self,body_q):
        T=local_matrix(self.binding[0].pipeline.solver.mj_model,self.name) if self.binding else transform_matrix(self.xform)
        if self.parent_body>=0:T=transform_matrix(np.asarray(body_q[self.parent_body]))@T
        return T

def rig():
    m=mujoco.MjModel.from_xml_path(str(BASE));out=[]
    for name,size in SIZES.items():
        T=local_matrix(m,name);q=np.zeros(4);mujoco.mju_mat2Quat(q,T[:3,:3].ravel());K=intrinsics(m,name,size)
        out.append(EpisodeCamera(name=name,width=size[0],height=size[1],fx=K[0,0],fy=K[1,1],cx=K[0,2],cy=K[1,2],xform=(*T[:3,3],*q[1:],q[0]),parent_frame='' if name=='zed_left' else name.split('_')[0]+'_link6',channels=('rgb','depth'),near=.005,far=8.))
    return tuple(out)
