"""Materialize the training-ready native tape model and logged visual draws."""
from pathlib import Path
import os,sys,json,hashlib,types
import xml.etree.ElementTree as ET
import numpy as np
import mujoco,cv2
from scipy.spatial.transform import Rotation
from .visual_dr import draw,augment,texture,hsv,fmt,arr,setv,quat,CAMERAS,realistic_texture
from . import realcell,wide_dr
ROOT=Path(__file__).resolve().parent
BASE=ROOT/'assets/native_scene.xml'
PLANE=json.loads((ROOT/'assets/background_params/table_plane.json').read_text())['world_plane']
def surface(x,y):return -(PLANE[0]*x+PLANE[1]*y+PLANE[3])/PLANE[2]
def materialize(seed=0,profile="realistic"):
 seed=int(seed);log=draw(seed,profile=profile)
 folder=ROOT/'assets/dr'/profile/f'seed_{seed:06d}';folder.mkdir(parents=True,exist_ok=True)
 signature=hashlib.sha256(BASE.read_bytes()+Path(__file__).read_bytes()+(ROOT/"visual_dr.py").read_bytes()+(ROOT/"realcell.py").read_bytes()+(ROOT/"realcell_photometric.json").read_bytes()+(ROOT/"realcell_geometry.json").read_bytes()+(ROOT/"wide_dr.py").read_bytes()+json.dumps(log,sort_keys=True).encode()).hexdigest()
 marker=folder/'draws.json'
 if marker.exists():
  old=json.loads(marker.read_text())
  if old.get('generator_sha256')==signature:return folder/'scene.xml',old
 tree=ET.parse(BASE);xml=tree.getroot();assets=xml.find('asset');compiler=xml.find('compiler');compiler.set('meshdir','');compiler.set('texturedir','')
 for el in assets:
  if el.get('file'):el.set('file',os.path.relpath((BASE.parent/el.get('file')).resolve(),folder))
 g=log['groups'];t=g['tape'];b=g['box'];bg=g['background'];li=g['light']
 inner=t['id']/2;core=inner+.0012;outer=t['od']/2
 for mesh in assets.findall('mesh'):
  name=mesh.get('name','')
  if not name.startswith('tape_ring_'):continue
  band=int(name.split('_')[2]);points=arr(mesh,'vertex').reshape(-1,3);r=np.linalg.norm(points[:,:2],axis=1)
  lo,hi=(.0368,.038) if band==0 else (.038,.0465);newlo,newhi=(inner,core) if band==0 else (core,outer)
  newr=newlo+(r-lo)/(hi-lo)*(newhi-newlo);points[:,:2]*=(newr/r)[:,None];points[:,2]*=t['height']/.024;setv(mesh,'vertex',points)
 tape=xml.find('.//body[@name="tape_tape_roll"]');old=arr(tape,'pos');R=Rotation.from_quat(np.roll(arr(tape,'quat'),-1)).as_matrix();normal=R[:,2]
 # small initial roll/pitch of the tape (it settles on the mat); the lowest rim point starts on the mat
 tilt=Rotation.from_euler('xy',[t.get('roll_deg',0.),t.get('pitch_deg',0.)],degrees=True).as_matrix();Rn=tilt@R@Rotation.from_euler('z',t['yaw_deg'],degrees=True).as_matrix()
 th=np.arccos(np.clip(abs(Rn[:,2]@normal),-1,1));lift=t['height']/2*np.cos(th)+outer*np.sin(th)
 center=np.array([t['x'],t['y'],surface(t['x'],t['y'])])+normal*(lift+.0001);setv(tape,'pos',center);setv(tape,'quat',quat(Rn))
 hues={'blue':t['blue_hue'],'beige':.11,'black':0.,'green':.36};sat=t['saturation'] if t['colour']!='black' else .05;val=t['value'] if t['colour']!='black' else .13
 for geom in tape.findall('geom'):
  band=int(geom.get('name').split('_')[2]);ri,ro=(inner,core) if band==0 else (core,outer)
  geom.set('mass',str(t['mass']*(ro*ro-ri*ri)/(outer*outer-inner*inner)/32));setv(geom,'rgba',np.r_[hsv(.11,.35,t['core_value']) if band==0 else hsv(hues[t['colour']],sat,val),1])
 house=xml.find('.//body[@name="drawer_housing"]');scale=np.array([b['length']/.25,b['width']/.15,b['height']/.155]);p=arr(house,'pos');p[:2]+=[b['dx'],b['dy']];p[2]=surface(*p[:2]);setv(house,'pos',p)
 H=Rotation.from_quat(np.roll(arr(house,'quat'),-1)).as_matrix()
 # small roll/pitch of the box (as if on an uneven spot); the lowest base corner stays on the mat
 Hn=Rotation.from_euler('xy',[b.get('roll_deg',0.),b.get('pitch_deg',0.)],degrees=True).as_matrix()@H@Rotation.from_euler('z',b['yaw_deg'],degrees=True).as_matrix();setv(house,'quat',quat(Hn))
 if abs(b.get('roll_deg',0.))+abs(b.get('pitch_deg',0.))>0:
  base=np.array([[xx,yy,0.] for xx in (-b['length']/2,b['length']/2) for yy in (-b['width']/2,b['width']/2)])@Hn.T+p
  p[2]+=max(0.,max(surface(*c[:2])-c[2] for c in base));setv(house,'pos',p)
 for body in [house,*house.findall('body')]:
  name=body.get('name');top='top_drawer' in name;bottom='bottom_drawer' in name
  if top or bottom:
   p=arr(body,'pos')*scale
   if top:p[0]=-b['opening'];p[2]+=b['split']
   if bottom:p[0]-=b.get('bottom_offset',0.)
   setv(body,'pos',p);j=body.find('joint');j.set('frictionloss',str(b['frictionloss']));j.set('damping',str(b['damping']));setv(j,'range',[0,b['opening']] if top else [-b['opening']+b.get('bottom_offset',0.),0])
   j.set('solreflimit',f"{b.get('stop_timeconst',.01)} 1")
   if top:
    # nose-down droop (passive pitch about the drawer's rear-bottom edge, spring reference set every substep from the
    # opening by native_cpu: front drop = droop_mm * opening/0.2 m) + spring-centred lateral play
    # one joint per body (the RSS/Newton importer merges multi-joint bodies): slide body -> droop body (pitch hinge at the
    # rear-bottom edge) -> inner body (lateral play) holding the drawer geoms
    L=.238*scale[0]*b.get('drawer_depth_scale',1.);piv=np.array([-.119*scale[0]+L,0,0])
    droop=ET.Element('body',name='drawer_top_drawer_droop',pos=fmt(piv))
    ET.SubElement(droop,'inertial',pos='0 0 0',mass='0.001',diaginertia='1e-6 1e-6 1e-6')
    ET.SubElement(droop,'joint',name='drawer_top_drawer_pitch',type='hinge',axis='0 1 0',pos='0 0 0',range='-0.15 0.02',limited='true',stiffness='40',damping='0.2',springref='0')
    innerb=ET.SubElement(droop,'body',name='drawer_top_drawer_inner',pos=fmt(-piv))
    ET.SubElement(innerb,'joint',name='drawer_top_drawer_play',type='slide',axis='0 1 0',range='-0.0025 0.0025',limited='true',stiffness='300',damping='0.5',springref=str(b.get('play_mm',0.)/1000))
    for el in [x for x in list(body) if x.tag in ('geom','site','body')]:body.remove(el);innerb.append(el)
    ET.SubElement(body,'inertial',pos='0 0 0',mass='0.001',diaginertia='1e-6 1e-6 1e-6');body.append(droop);body=innerb
  for geom in body.findall('geom'):
   p=arr(geom,'pos')*scale;s=arr(geom,'size')*scale
   if top or bottom:
    zscale=1+(-1 if top else 1)*b['split']/.076;p[2]*=zscale;s[2]*=zscale
    # drawer inner depth (front fixed) and width clearance: only smaller, so no drawer/housing interpenetration
    front=-.119*scale[0];k=b.get('drawer_depth_scale',1.);kw=b.get('drawer_width_clear',1.)
    if 'front' not in geom.get('name',''):p[0]=front+(p[0]-front)*k;s[0]*=k if s[0]>.01 else 1.
    p[1]*=kw;s[1]*=kw if s[1]>.01 else 1.
   if geom.get('name')=='drawer_shelf':p[2]+=b['split']
   thin=int(np.argmin(s));s[thin]*=b['wall_scale']*(b.get('drawer_wall_scale',1.) if (top or bottom) else b.get('housing_wall_scale',1.));setv(geom,'pos',p);setv(geom,'size',s)
  if top or bottom:
   height=.068*scale[2]*zscale;ww=.14*scale[1];nw=b['notch_width'];nd=b['notch_depth']
   low=next(x for x in body.findall('geom') if x.get('name','').endswith('front_low'));p=arr(low,'pos');s=arr(low,'size');p[2]=(height-nd)/2;s[2]=p[2];setv(low,'pos',p);setv(low,'size',s)
   for ear in [x for x in body.findall('geom') if 'front_ear' in x.get('name','')]:
    p=arr(ear,'pos');s=arr(ear,'size');p[1]=np.sign(p[1])*(ww+nw)/4;p[2]=height-nd/2;s[1]=(ww-nw)/4;s[2]=nd/2;setv(ear,'pos',p);setv(ear,'size',s)
 panels=list(house.iter('geom'));volumes=np.array([8*np.prod(arr(x,'size')) for x in panels]);masses=b['mass']*volumes/volumes.sum()
 colour=np.full(3,b['value']) if b['material']=='white' else hsv(.10,.08,b['value']) if b['material']=='offwhite' else np.array([.73,.74,.75]) if b['material']=='grey' else np.array([.79,.85,.83]) if b['material']=='pastel' else hsv(b['hue'],b['saturation'],b['value'])
 boxmat=ET.SubElement(assets,'material',name='dr_box_material',rgba=fmt(np.r_[colour,1]),specular='.12',shininess='.1')
 if b['material']=='wood':
  im=texture('wood',{**bg,'hue':.2,'saturation':.5,'value':.85},bg['texture_seed']+3);cv2.imwrite(str(folder/'box.png'),cv2.cvtColor(im,cv2.COLOR_RGB2BGR));ET.SubElement(assets,'texture',name='dr_box_texture',type='2d',file='box.png');boxmat.set('texture','dr_box_texture');boxmat.set('rgba','1 1 1 1')
 for el,mass in zip(panels,masses):
  el.set('mass',str(mass));el.set('material','dr_box_material')
  if 'rgba' in el.attrib:del el.attrib['rgba']  # let the drawn box material colour show
 # drawers: white but not identical to the housing (brightness, specular)
 dcol=np.clip(colour*(1+b.get('drawer_value_delta',0.)),0,1)
 ET.SubElement(assets,'material',name='dr_drawer_material',rgba=fmt(np.r_[dcol,1]),specular=str(b.get('drawer_specular',.12)),shininess='.1')
 for dr in house.iter('body'):
  for el in dr.findall('geom'):
   if b['material']!='wood':el.set('material','dr_drawer_material')
 # visible seam/gap lines at the housing front around the top-drawer opening (visual only)
 fx=-.125*scale[0]-.0004;wy=.0735*scale[1];zs=.0775*scale[2]+b['split'];zt=.152*scale[2];sc_=np.clip(colour*b.get('seam_dark',.75),0,1)
 for i,(pp,ss) in enumerate((([fx,0,zs+.0012],[.0004,wy,.0007]),([fx,0,zt],[.0004,wy,.0007]),([fx,-wy+.0008,(zs+zt)/2],[.0004,.0007,(zt-zs)/2]),([fx,wy-.0008,(zs+zt)/2],[.0004,.0007,(zt-zs)/2]))):
  ET.SubElement(house,'geom',name=f'drawer_seam_{i}',type='box',pos=fmt(pp),size=fmt(ss),rgba=fmt(np.r_[sc_,1]),contype='0',conaffinity='0',group='1',mass='0')
 # the drooping/playing top drawer is held by its joints; no housing contact (its small clearance is below the contact margin)
 con=xml.find('contact') if xml.find('contact') is not None else ET.SubElement(xml,'contact')
 ET.SubElement(con,'exclude',body1='drawer_housing',body2='drawer_top_drawer_inner')
 realcell.cell_textures_materials(xml,assets,folder,bg,profile,json.loads((ROOT/'randomization.yaml').read_text())['params'])
 # Keep the invisible inherited proxy beyond the drawn housing, including yaw.
 corners=np.array([[xx,yy,zz] for xx in [-b['length']/2-.001,b['length']/2+.001] for yy in [-b['width']/2-.001,b['width']/2+.001] for zz in [0,b['height']+.001]])
 house_R=Rotation.from_quat(np.roll(arr(house,'quat'),-1)).as_matrix()
 rear_x=float((corners@house_R.T+arr(house,'pos'))[:,0].max())
 # Real cell (tape_v3_real): the box stands against the rear border; the proxy's front face IS that border (x=.7425 by the
 # home-frame corner fit), moved further back only if a drawn footprint would intersect it.
 border=json.loads((ROOT/'randomization.yaml').read_text())['params']['border_front_face_x_m']
 proxy_shift=max(border-(.728-.003),rear_x+.001-(.728-.003))
 wide=bool(g.get('wide',{}).get('on',False)) and log['seed']!=0
 if wide:
  ln={k.split('.',1)[1]:v for k,v in json.loads((ROOT/'randomization.yaml').read_text())['groups']['light']['nominal'].items()}
  li=wide_dr.widen(li,ln,('key','ambient','azimuth_deg','elevation_deg','temperature','fill','window'));li['key']=max(li['key'],.1);li['ambient']=float(np.clip(li['ambient'],.15,.8))
 realcell.fixture_finish_and_lights(xml,bg,li,proxy_shift,profile)
 if wide:log['wide']=wide_dr.apply(xml,assets,folder,log['seed'],label_bodies=('drawer_housing','drawer_top_drawer_inner'))
 log['geometry']={'od':t['od'],'id':t['id'],'height':t['height'],'box_length':b['length'],'box_width':b['width'],'box_height':b['height'],'opening':b['opening'],'box_mass':float(masses.sum()),'mass_partition':{body.get('name'):sum(float(x.get('mass')) for x in body.findall('geom')) for body in [house,*house.findall('body')]},'tape_center':center.tolist(),'pegboard_proxy_shift_m':proxy_shift,'housing_rear_x_m':rear_x,'pegboard_clearance_m':(.728-.003+proxy_shift-rear_x),'housing_center':arr(house,'pos').tolist(),'minimum_drawer_width_clearance':.136*scale[1]-2*.002*(b['wall_scale']-1)-t['od']}
 log['generator_sha256']=signature;ET.indent(tree);
 apply_camera_jitter(xml,log)
 tree.write(folder/'scene.xml');marker.write_text(json.dumps(log,indent=2)+'\n');return folder/'scene.xml',log

from .realcell import apply_camera_jitter
