"""Success bounds derived from the actual drawn drawer and tape, never nominal constants."""
import numpy as np
import mujoco
class TapeChecker:
 def __init__(self,m,draws):self.m=m;self.draws=draws
 def evaluate(self,d):
  m=self.m;tb=m.body('tape_tape_roll').id;db=m.body('drawer_top_drawer_inner' if mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'drawer_top_drawer_inner')>=0 else 'drawer_top_drawer').id;R=d.xmat[db].reshape(3,3);p=R.T@(d.xpos[tb]-d.xpos[db]);j=m.joint('drawer_top_drawer_slide').id
  floor=m.geom('drawer_top_drawer_bottom').id;side=m.geom('drawer_top_drawer_side1').id;front=m.geom('drawer_top_drawer_front_low').id;back=m.geom('drawer_top_drawer_back').id
  xlo=m.geom_pos[front,0]+m.geom_size[front,0];xhi=m.geom_pos[back,0]-m.geom_size[back,0];yhi=abs(m.geom_pos[side,1])-m.geom_size[side,1];z=m.geom_pos[floor,2]+m.geom_size[floor,2]
  geo=self.draws['geometry'];rad=geo['od']/2;h=geo['height'];flat=abs(float(R[:,2]@d.xmat[tb].reshape(3,3)[:,2]));opening=float(m.jnt_range[j,1]-d.qpos[m.jnt_qposadr[j]])
  inside=bool(p[0]-rad>xlo-.001 and p[0]+rad<xhi+.001 and abs(p[1])+rad<yhi+.001 and abs(p[2]-(z+h/2))<.004 and flat>.98)
  return dict(success=bool(inside and opening<.004),inside=inside,opening_mm=opening*1000,tape_local=p.tolist(),flat_dot=flat,bounds=[float(xlo),float(xhi),float(yhi),float(z)])
