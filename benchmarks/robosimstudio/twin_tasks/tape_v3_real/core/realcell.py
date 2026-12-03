"""Real YAM cell appearance shared by the v3 real-cell tasks (tape_v3_real, insert_plate_real; scissor_hang_real has its
own older pipeline). Mat texture, near-field 3D cell geometry, far-field backdrop photo, robot/table/mat materials, white arm shells, mat placement, fixture finish,
lights and per-episode camera jitter."""
import json,os
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np,cv2
from scipy.spatial.transform import Rotation
from .visual_dr import texture,realistic_texture,hsv,fmt,arr,setv,quat

def cell_textures_materials(xml,assets,folder,bg,profile,params):
  # Real cell: no photos of near-field surfaces.
  # Mat = clean procedural grid (fitted colours); desk top, wooden window sill and the aluminium post are simple 3D
  # visual geometry with flat fitted materials (realcell_geometry.json), lit and shadowed by the scene lights; the only
  # photo is the far field beyond the window, on a large plane 3 m out (no near-field content, negligible parallax).
  real_dir=Path(__file__).resolve().parent/'assets/real_textures'
  if bg['wall']=='real':
   geo=json.loads((Path(__file__).resolve().parent/'realcell_geometry.json').read_text());col=geo['colours']
   for mesh in assets.findall('mesh'):
    if mesh.get('name')=='backdrop_quad':mesh.set('file',os.path.relpath(real_dir/'backdrop_far_quad.obj',folder))
   for gname in ('side_table','table_top','floor'):
    gm=xml.find(f'.//geom[@name="{gname}"]')
    if gm is not None:gm.set('rgba','0 0 0 0')
   bd=xml.find('.//geom[@name="backdrop_tex"]');bd.set('rgba','1 1 1 1');bd.set('pos','0 0 0')
   tb=xml.find('.//body[@name="table"]');k=bg['wall_value']/.69
   ph_al=json.loads((Path(__file__).resolve().parent/'realcell_photometric.json').read_text())['albedo']
   col={k:ph_al.get(k,v) for k,v in col.items()}   # photometric fit overrides the geometry file's starting colours
   for nm,c,spec in (('cell_desk_mat',col['desk'],'.15'),('cell_plate_mat',col['plate'],'.3'),('cell_sill_mat',col['sill'],'.2'),('cell_apron_mat',col['apron'],'.15'),('cell_post_mat',col['post'],'.5')):
    ET.SubElement(assets,'material',name=nm,rgba=fmt(np.r_[np.clip(np.array(c)*k,0,1),1]),specular=spec,shininess='.2')
   x0,x1=geo['desk_x'];y0,y1=geo['desk_y'];z=geo['desk_top_z']
   boxes=[('cell_desk','cell_desk_mat',[(x0+x1)/2,(y0+y1)/2,z-.01],[(x1-x0)/2,(y1-y0)/2,.01]),
          ('cell_apron','cell_apron_mat',[(geo['sill_front_x']+geo['sill_back_x'])/2,sum(geo['sill_y'])/2,(z+geo['sill_top_z']-geo['sill_cap_thick'])/2],[(geo['sill_back_x']-geo['sill_front_x'])/2,(geo['sill_y'][1]-geo['sill_y'][0])/2,(geo['sill_top_z']-geo['sill_cap_thick']-z)/2]),
          ('cell_sill','cell_sill_mat',[(geo['sill_front_x']-.004+geo['sill_back_x'])/2,sum(geo['sill_y'])/2,geo['sill_top_z']-geo['sill_cap_thick']/2],[(geo['sill_back_x']-geo['sill_front_x']+.004)/2,(geo['sill_y'][1]-geo['sill_y'][0])/2,geo['sill_cap_thick']/2]),
          ('cell_plate','cell_plate_mat',[sum(geo['plate_x'])/2,sum(geo['plate_y'])/2,z+geo['plate_thick']/2],[(geo['plate_x'][1]-geo['plate_x'][0])/2,(geo['plate_y'][1]-geo['plate_y'][0])/2,geo['plate_thick']/2]),
          ('cell_post','cell_post_mat',[geo['post_xy'][0],geo['post_xy'][1],(geo['sill_top_z']+geo['post_top_z'])/2],[geo['post_half'][0],geo['post_half'][1],(geo['post_top_z']-geo['sill_top_z'])/2])]
   for nm,mt,p,h in boxes:ET.SubElement(tb,'geom',name=nm,type='box',pos=fmt(p),size=fmt(h),material=mt,contype='0',conaffinity='0',group='1',mass='0')
  for tex in assets.findall('texture'):
   name=tex.get('name')
   if name not in ['kbs_tex_mat','backdrop_tex']:continue
   if (name=='kbs_tex_mat' and bg['surface']=='real') or (name=='backdrop_tex' and bg['wall']=='real'):
    src=real_dir/('mat_real.png' if name=='kbs_tex_mat' else 'backdrop_real.png')
    gain=bg['value']/.9 if name=='kbs_tex_mat' else bg['wall_value']/.69   # DR brightness around the baked nominal (yaml means .9/.69)
    sat=bg.get('mat_saturation',1.) if name=='kbs_tex_mat' else 1.
    if abs(gain-1)<1e-9 and abs(sat-1)<1e-9:tex.set('file',os.path.relpath(src,folder));continue
    im=cv2.imread(str(src)).astype(np.float32)*gain
    if abs(sat-1)>1e-9:lum=im.mean(2,keepdims=True);im=lum+(im-lum)*sat   # mat chroma (foam tint + blue lines)
    target=folder/(name+'_real.png');cv2.imwrite(str(target),np.uint8(np.clip(im,0,255)));tex.set('file',target.name);continue
   
   if name=='backdrop_tex' and bg['wall']=='source':
    original=cv2.cvtColor(cv2.imread(str((folder/tex.get('file')).resolve())),cv2.COLOR_BGR2RGB);gain=.8*bg['wall_value']/.65;im=np.uint8(np.clip(original.astype(float)*gain,0,255));target=folder/'source_backdrop.png';cv2.imwrite(str(target),cv2.cvtColor(im,cv2.COLOR_RGB2BGR));tex.set('file',target.name);continue
   painter=realistic_texture if profile=='realistic' else texture
   im=painter(bg['surface'] if name=='kbs_tex_mat' else bg['wall'],bg,bg['texture_seed']+(name=='backdrop_tex'),wall=name=='backdrop_tex',**({'n':1024} if name=='kbs_tex_mat' and bg['surface']=='grid_real' else {}));path=folder/(name+'.png');cv2.imwrite(str(path),cv2.cvtColor(im,cv2.COLOR_RGB2BGR));tex.set('file',path.name)
  for mat in assets.findall('material'):
   name=mat.get('name','')
   if name in ['left_black','right_black','frame_black']:
    col=arr(mat,'rgba','0.08 0.08 0.09 1');col[:3]*=bg['robot_gain'];setv(mat,'rgba',col)
   elif name=='d405_grey':setv(mat,'rgba',[bg['housing_value']]*3+[1])
   elif name in ['table_mat','floor_mat','mat_mat']:setv(mat,'rgba',np.r_[hsv(bg['hue'],bg['saturation'],bg['value']*(.12 if name=='table_mat' and bg.get('table')=='dark' else 1)),1])
  # Real YAM: white upper-arm (link2) and forearm (link3) shells, black motors/wrist/gripper.
  shell={'white':np.full(3,bg['arm_shell_value']),'grey':np.full(3,.55*bg['arm_shell_value']),'black':np.array([.08,.08,.09])}[bg['arm_shell']]
  for side in ('left','right'):
   ET.SubElement(assets,'material',name=side+'_shell',rgba=fmt(np.r_[shell*bg['robot_gain'] if bg['arm_shell']!='black' else shell,1]),specular='.25',shininess='.3')
   for link in ('link2','link3'):
    # Real YAM paint per face (voted from real zed_left frames): the shell part of link2/link3
    # is white, the elbow/shoulder housings are black. The original mesh geom stays as the (hidden, group 3) collider.
    body=xml.find(f'.//body[@name="{side}_{link}"]');paint=Path(__file__).resolve().parent/'assets/arm_paint'
    for geom in list(body.findall('geom')):
     if geom.get('mesh')!=f'{side}_{link}':continue
     if not (paint/f'{link}_white.stl').exists():geom.set('material',side+'_shell');continue
     geom.set('group','3')
     for part,mat in (('white',side+'_shell'),('black',side+'_black')):
      mname=f'{side}_{link}_{part}'
      if xml.find(f'asset/mesh[@name="{mname}"]') is None:ET.SubElement(assets,'mesh',name=mname,file=os.path.relpath(paint/f'{link}_{part}.stl',folder))
      ET.SubElement(body,'geom',name=f'{side}_{link}_vis_{part}',type='mesh',mesh=mname,pos=geom.get('pos','0 0 0'),quat=geom.get('quat','1 0 0 0'),material=mat,contype='0',conaffinity='0',group='1',mass='0')
  # Fitted photometric nominal (realcell_photometric.json); DR keeps its relative spread around it.
  ph=json.loads((Path(__file__).resolve().parent/'realcell_photometric.json').read_text());al=ph['albedo']
  rg=bg['robot_gain']
  for side in ('left','right'):
   for mat in assets.findall('material'):
    nm=mat.get('name')
    if nm==side+'_shell' and bg['arm_shell']=='white':setv(mat,'rgba',np.r_[np.clip(np.array(al['arm_shell'])*bg['arm_shell_value']/.86*rg,0,1),1]);mat.set('emission',str(ph['emission']['arm_shell']))
    elif nm==side+'_black':setv(mat,'rgba',np.r_[np.clip(np.array(al['arm_black'])*rg,0,1),1]);mat.set('specular','.8');mat.set('shininess','.15')   # anodised/painted black: visible highlights
   ET.SubElement(assets,'material',name=side+'_gripper_mat',rgba=fmt(np.r_[np.clip(np.array(al['gripper'])*rg,0,1),1]),specular='.3',shininess='.3')
   for b in xml.iter('body'):
    bn=b.get('name','')
    if bn.startswith(side+'_') and any(k in bn for k in ('_gripper','_tip_')):
     for gm in b.findall('geom'):
      if gm.get('material')==side+'_black':gm.set('material',side+'_gripper_mat')
  for mat in assets.findall('material'):
   if mat.get('name')=='d405_grey':setv(mat,'rgba',np.r_[np.clip(np.array(al['cam_mount'])*bg['housing_value']/.73,0,1),1])
   if mat.get('name')=='frame_black':setv(mat,'rgba',np.r_[np.clip(np.array(al['frame'])*rg,0,1),1])
  # Real mat placement (params.mat_offset_table_frame_m): visual quad and support box move together.
  off=params['mat_offset_table_frame_m']
  for gname in ('mat','mat_tex'):
   gm=xml.find(f'.//geom[@name="{gname}"]');setv(gm,'pos',arr(gm,'pos','0 0 0')+np.r_[off,0])
  # The real-mat texture carries absolute colours; drop the inherited blue-grey geom tint for it.
  if bg['surface'] in ('grid_real','real'):xml.find('.//geom[@name="mat_tex"]').set('rgba',fmt(np.r_[np.clip(np.array(al.get('mat',[1,1,1])),0,1),1]) if bg['surface']=='real' else '1 1 1 1')

def fixture_finish_and_lights(xml,bg,li,pegboard_shift=0.,profile="realistic"):
  # Existing fixtures keep their colliders; change their visible finish only.
  for el in xml.findall('.//geom'):
   name=el.get('name','')
   if any(x in name for x in ['pegboard','riser','gantry','fixture']):
    alpha=arr(el,'rgba','0.5 0.5 0.5 1')[3];setv(el,'rgba',np.r_[hsv(bg['wall_hue'],bg['saturation'],bg['wall_value']),alpha])
   if name=='pegboard' and profile=='realistic':
    pos=arr(el,'pos');pos[0]+=pegboard_shift;setv(el,'pos',pos)
  real_lights(xml,li)

def real_lights(xml,li):
  world=xml.find('worldbody')
  for el in list(world.findall('light')):world.remove(el)
  temp=(li['temperature']-3200)/4800;col=np.array([1.12,1.,.8])*(1-temp)+np.array([.86,1,1.13])*temp
  for i in range(li['count']):
   az=np.radians(li['azimuth_deg']+i*120);el=np.radians(li['elevation_deg']);direction=[np.cos(el)*np.cos(az),np.cos(el)*np.sin(az),-np.sin(el)]
   ET.SubElement(world,'light',name=f'dr_light_{i}',pos='.4 -.3 1.5',dir=fmt(direction),directional='true',diffuse=fmt(col*li['key']/(1 if i==0 else 3)),castshadow=str(li['shadows']).lower(),bulbradius=str(li.get('bulb_radius',.6)))   # shadows only in DR (weak, several lights): the real ones are faint/diffuse
  head=xml.find('visual/headlight');setv(head,'ambient',[li['ambient']]*3);setv(head,'diffuse',col*.25)
  # window backlight (from beyond the glass, slightly downward): rim light on arms/objects, no shadow
  wd=np.array([-1.,0.,-.5]);wd/=np.linalg.norm(wd)
  ET.SubElement(world,'light',name='dr_window',pos='1.5 -.3 .8',dir=fmt(wd),directional='true',diffuse=fmt(col*li.get('window',.25)),castshadow='false')
  # room fill from behind the robots (lights the camera-facing sides: sill apron, arm fronts); no shadow
  fd=np.array([1.,0.,-.35]);fd/=np.linalg.norm(fd)
  ET.SubElement(world,'light',name='dr_fill',pos='-.6 -.3 .8',dir=fmt(fd),directional='true',diffuse=fmt(col*li.get('fill',.3)),castshadow='false')
  # explicit scene statistic: the far backdrop plane would otherwise inflate the extent (15 m) and the shadow-map clip
  st=xml.find('statistic') if xml.find('statistic') is not None else ET.SubElement(xml,'statistic');st.set('extent','1.5');st.set('center','0.3 -0.3 0.2')
  # renderer shadows (no baked shadows): high-resolution shadow map so arm/object shadows are smooth
  vis=xml.find('visual')
  q=vis.find('quality') if vis.find('quality') is not None else ET.SubElement(vis,'quality');q.set('shadowsize','8192')

def apply_arm_calib(xml,log):
 """Arm-to-arm calibration error: the right arm base pose relative to the left (group arm_calib; seed 0 = refined)."""
 v=log['groups'].get('arm_calib')
 if not log['seed'] or not v:return
 b=xml.find('.//body[@name="right_base"]')
 if b is None:return
 setv(b,'pos',arr(b,'pos','0 0 0')+np.array([v['right_base.dx_mm'],v['right_base.dy_mm'],v['right_base.dz_mm']])/1000)
 R=Rotation.from_quat(np.roll(arr(b,'quat','1 0 0 0'),-1)).as_matrix();setv(b,'quat',quat(Rotation.from_euler('xyz',[v['right_base.roll_deg'],v['right_base.pitch_deg'],v['right_base.yaw_deg']],degrees=True).as_matrix()@R))

def apply_camera_jitter(xml,log):
 apply_arm_calib(xml,log)
 if not log['seed']:return
 v=log['groups']['camera']
 for name in ('zed_left','left_wrist','right_wrist'):
  c=xml.find(f'.//camera[@name="{name}"]');delta=np.array([v[name+'.'+axis+'_mm'] for axis in ['tx','ty','tz']])/1000
  angles=[v[name+'.'+axis+'_deg'] for axis in ['rx','ry','rz']];R=Rotation.from_quat(np.roll(arr(c,'quat'),-1)).as_matrix();setv(c,'pos',arr(c,'pos')+delta);setv(c,'quat',quat(R@Rotation.from_euler('xyz',angles,degrees=True).as_matrix()))
  gain=v[name+'.focal_gain']
  # MJCF exported by MuJoCo stores focal/principal in sensor units; pixel sensor size equals resolution here.
  key='focalpixel' if c.get('focalpixel') is not None else 'focal';setv(c,key,arr(c,key)*gain)
  key='principalpixel' if c.get('principalpixel') is not None else 'principal';setv(c,key,arr(c,key)-np.array([v[name+'.cx_px'],v[name+'.cy_px']]))

