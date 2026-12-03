"""Materialize the insert-plate scene for a seed: the shared real cell (tape_v3_real base MJCF + realcell appearance) with
the tape and drawer box removed, plus this task's objects: a cork plate lying on a stack of two filament boxes and a
bamboo dish rack (two rails, cross dowels, 9 mm x 70 mm pegs). Seed 0 = real-cell nominal (no camera/image effects)."""
from pathlib import Path
import os,json,hashlib,copy
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
from .shared import realcell,visual_dr,TAPE_CORE,TAPE_BASE,wide_dr
fmt,arr,setv,hsv,quat=visual_dr.fmt,visual_dr.arr,visual_dr.setv,visual_dr.hsv,visual_dr.quat
ROOT=Path(__file__).resolve().parent
CONFIG=ROOT/'randomization.yaml'
PLANE=json.loads((TAPE_CORE/'assets/background_params/table_plane.json').read_text())['world_plane']
SHARED_GROUPS=('background','light','image','camera','robot_start','wide','arm_calib')

def surface(x,y):return -(PLANE[0]*x+PLANE[1]*y+PLANE[3])/PLANE[2]
def table_R():
    n=np.array(PLANE[:3],float);n/=np.linalg.norm(n)*np.sign(n[2]);z=np.array([0,0,1.])
    v=np.cross(z,n);s=np.linalg.norm(v)
    return np.eye(3) if s<1e-9 else Rotation.from_rotvec(v/s*np.arcsin(s)).as_matrix()

def spec():
    """Common groups/params are read from tape_v3_real's randomization.yaml (single source); object groups from ours."""
    tape=json.loads((TAPE_CORE/'randomization.yaml').read_text());own=json.loads(CONFIG.read_text())
    out=copy.deepcopy(tape);out['groups']={k:v for k,v in tape['groups'].items() if k in SHARED_GROUPS};out['groups'].update(own['groups'])
    out['params']={**tape['params'],**own.get('params',{})};return out

def draw(seed):
    s=spec();log=visual_dr.draw(seed,config=s);log['task']='insert_plate';return log,s

def geometry(g):
    """Derived object geometry (metres, body frames) from one draw; also used by the success checker."""
    p,h,b=g['plate'],g['holder'],g['boxes']
    xs=(np.arange(h['peg_count'])-(h['peg_count']-1)/2)*h['peg_pitch']
    return {'plate_radius':p['diameter']/2,'plate_thickness':p['thickness'],'rail_half':[h['rail_length']/2,h['rail_width']/2,h['rail_height']/2],
            'rail_y':[-h['spacing']/2,h['spacing']/2],'peg_x':xs.tolist(),'peg_radius':h['peg_diameter']/2,'peg_length':h['peg_length'],   # measured 6.9 cm rail to tip
           
            'peg_tilt_deg':h['peg_tilt_deg'],'rung_x':[-h['rung_x'],h['rung_x']],
            'box_bottom':[b['bottom_length']/2,b['bottom_width']/2,b['bottom_height']/2],'box_top':[b['top_length']/2,b['top_width']/2,b['top_height']/2]}

def materialize(seed=0,profile='realistic'):
    seed=int(seed);log,s=draw(seed);g=log['groups'];bg,li=g['background'],g['light']
    folder=ROOT/'assets/dr'/profile/f'seed_{seed:06d}';folder.mkdir(parents=True,exist_ok=True)
    sig=hashlib.sha256(TAPE_BASE.read_bytes()+Path(__file__).read_bytes()+(TAPE_CORE/'realcell.py').read_bytes()+(TAPE_CORE/'realcell_geometry.json').read_bytes()+(TAPE_CORE/'wide_dr.py').read_bytes()+(TAPE_CORE/'realcell_photometric.json').read_bytes()+(TAPE_CORE/'realcell_photometric.json').read_bytes()+(TAPE_CORE/'visual_dr.py').read_bytes()+json.dumps(log,sort_keys=True).encode()).hexdigest()
    marker=folder/'draws.json'
    if marker.exists():
        old=json.loads(marker.read_text())
        if old.get('generator_sha256')==sig:return folder/'scene.xml',old
    tree=ET.parse(TAPE_BASE);xml=tree.getroot();assets=xml.find('asset');comp=xml.find('compiler');comp.set('meshdir','');comp.set('texturedir','')
    for el in assets:
        if el.get('file'):el.set('file',os.path.relpath((TAPE_BASE.parent/el.get('file')).resolve(),folder))
    world=xml.find('worldbody')
    for name in ('tape_tape_roll','drawer_housing'):world.remove(world.find(f'body[@name="{name}"]'))
    for mesh in list(assets.findall('mesh')):
        if mesh.get('name','').startswith('tape_ring_'):assets.remove(mesh)
    realcell.cell_textures_materials(xml,assets,folder,bg,profile,s['params'])
    wide=bool(g.get('wide',{}).get('on',False)) and seed!=0
    if wide:
        ln={k.split('.',1)[1]:v for k,v in s['groups']['light']['nominal'].items()}
        li=wide_dr.widen(li,ln,('key','ambient','azimuth_deg','elevation_deg','temperature','fill','window'));li['key']=max(li['key'],.1);li['ambient']=float(np.clip(li['ambient'],.15,.8))
    realcell.fixture_finish_and_lights(xml,bg,li,s['params']['border_front_face_x_m']-(.728-.003),profile)
    if wide:log['wide']=wide_dr.apply(xml,assets,folder,seed,label_bodies=('insert_boxes','insert_holder'))
    geo=geometry(g);add_objects(xml,assets,g,geo)
    log['geometry']=geo;log['generator_sha256']=sig;ET.indent(tree);realcell.apply_camera_jitter(xml,log)
    tree.write(folder/'scene.xml');marker.write_text(json.dumps(log,indent=2,default=float)+'\n');return folder/'scene.xml',log

def _mat(assets,name,rgb,spec='.1',shin='.1'):
    ET.SubElement(assets,'material',name=name,rgba=fmt(np.r_[np.clip(rgb,0,1),1]),specular=spec,shininess=shin)

def add_objects(xml,assets,g,geo):
    p,h,b=g['plate'],g['holder'],g['boxes'];world=xml.find('worldbody');Rt=table_R()
    # materials (colours measured from the clean real episodes' frames; see randomization.yaml evidence)
    _mat(assets,'ins_cork',hsv(p['hue'],p['saturation'],p['value']),'.05','.05')
    _mat(assets,'ins_cork_ring',hsv(p['hue'],p['saturation'],p['value']*.82),'.05','.05')
    _mat(assets,'ins_bamboo',hsv(h['hue'],h['saturation'],h['value']),'.15','.2')
    _mat(assets,'ins_box_white',np.full(3,b['white_value']),'.2','.2')
    _mat(assets,'ins_box_teal',hsv(b['teal_hue'],b['teal_saturation'],b['teal_value']),'.2','.2')
    _mat(assets,'ins_box_window',np.array([.12,.13,.16]),'.4','.4')
    # box stack: static furniture standing on the mat
    bb,bt=geo['box_bottom'],geo['box_top']
    c=np.array([b['x'],b['y']]);base=np.r_[c,surface(*c)]
    R=Rt@Rotation.from_euler('z',b['yaw_deg'],degrees=True).as_matrix()
    boxes=ET.SubElement(world,'body',name='insert_boxes',pos=fmt(base),quat=fmt(quat(R)))
    ET.SubElement(boxes,'geom',name='boxes_bottom',type='box',size=fmt(bb),pos=fmt([0,0,bb[2]]),material='ins_box_white',friction='.6',mass='.4')
    ET.SubElement(boxes,'geom',name='boxes_bottom_window',type='box',size=fmt([.0005,bb[1]*.32,bb[2]*.42]),pos=fmt([-bb[0]-.0005,0,bb[2]]),material='ins_box_window',contype='0',conaffinity='0',group='1',mass='0')
    Rtop=Rotation.from_euler('z',b['top_yaw_deg'],degrees=True).as_matrix();ztop=2*bb[2]+bt[2]
    top=ET.SubElement(boxes,'body',name='insert_boxes_top',pos=fmt([b['top_dx'],b['top_dy'],ztop]),quat=fmt(quat(Rtop)))
    ET.SubElement(top,'geom',name='boxes_top',type='box',size=fmt(bt),material='ins_box_white',friction='.6',mass='.4')
    ET.SubElement(top,'geom',name='boxes_top_teal',type='box',size=fmt([bt[0],.0005,bt[2]]),pos=fmt([0,bt[1]+.0005,0]),material='ins_box_teal',contype='0',conaffinity='0',group='1',mass='0')
    # plate: free cork disc lying on the top box
    top_surface_local=np.array([b['top_dx'],b['top_dy'],ztop+bt[2]])+Rtop@np.array([p['dx'],p['dy'],0])
    ppos=base+R@(top_surface_local+np.array([0,0,p['thickness']/2+.0005]))
    plate=ET.SubElement(world,'body',name='insert_plate',pos=fmt(ppos),quat=fmt(quat(R@Rtop@Rotation.from_euler('z',p['yaw_deg'],degrees=True).as_matrix())))
    ET.SubElement(plate,'freejoint',name='insert_plate_free')
    ET.SubElement(plate,'geom',name='plate_disc',type='cylinder',size=fmt([geo['plate_radius'],p['thickness']/2]),material='ins_cork',mass=fmt([p['mass']]),friction='.9 .01 .001',condim='4',solref='.004 1')
    ET.SubElement(plate,'geom',name='plate_ring',type='cylinder',size=fmt([.019,.0002]),pos=fmt([0,0,p['thickness']/2+.0002]),material='ins_cork_ring',contype='0',conaffinity='0',group='1',mass='0')
    ET.SubElement(plate,'geom',name='plate_ring_in',type='cylinder',size=fmt([.0165,.00025]),pos=fmt([0,0,p['thickness']/2+.0003]),material='ins_cork',contype='0',conaffinity='0',group='1',mass='0')
    # dish rack: free bamboo body (rails on the mat, cross dowels, vertical pegs)
    hc=np.array([h['x'],h['y']]);hpos=np.r_[hc,surface(*hc)];HR=Rt@Rotation.from_euler('z',h['yaw_deg'],degrees=True).as_matrix()
    if abs(h.get('roll_deg',0.))+abs(h.get('pitch_deg',0.))>0:
        # small roll/pitch of the rack (uneven spot); lifted so that no rail bottom corner goes below where
        # the untilted rack's would be (one corner touching the mat)
        rl,rw,_=geo['rail_half'];base=np.array([[x,y+s,0.] for y in geo['rail_y'] for x in (-rl,rl) for s in (-rw,rw)])
        HT=Rt@Rotation.from_euler('xy',[h.get('roll_deg',0.),h.get('pitch_deg',0.)],degrees=True).as_matrix()@Rotation.from_euler('z',h['yaw_deg'],degrees=True).as_matrix()
        hpos=hpos+np.array([0,0,max(0.,float(np.max((base@HR.T)[:,2]-(base@HT.T)[:,2])))]);HR=HT
    rack=ET.SubElement(world,'body',name='insert_holder',pos=fmt(hpos),quat=fmt(quat(HR)))
    # the rack is a fixed, unmoving body (pose set per episode, welded to the world)
    rl,rw,rh=geo['rail_half'];n=0;total=h['mass']
    parts=[]
    for k,y in enumerate(geo['rail_y']):
        parts.append(('holder_rail_%d'%k,'box',[rl,rw,rh],[0,y,rh],None))
        for i,x in enumerate(geo['peg_x']):
            # real rack: pegs lean along the rail (x); total height = rail + L*cos(tilt) = 8.5 cm
            tilt=np.radians(h['peg_tilt_deg']);L=geo['peg_length'];d=np.array([np.sin(tilt),0,np.cos(tilt)]);c0=np.array([x,y,2*rh])+d*L/2   # peg foot set into the rail so the top stays at 8.5 cm
            parts.append(('holder_peg_%d_%d'%(k,i),'cylinder',[geo['peg_radius'],L/2],c0.tolist(),d))
    for j,x in enumerate(geo['rung_x']):
        parts.append(('holder_rung_%d'%j,'cylinder',[geo['peg_radius'],h['spacing']/2],[x,0,rh],np.array([0,1.,0])))
    vols=[np.prod(sz)*8 if t=='box' else np.pi*sz[0]**2*2*sz[1] for _,t,sz,_,_ in parts];vs=sum(vols)
    for (name,t,sz,pos,axis),v in zip(parts,vols):
        el=ET.SubElement(rack,'geom',name=name,type=t,size=fmt(sz),pos=fmt(pos),material='ins_bamboo',mass=fmt([total*v/vs]),friction='.7 .01 .001',condim='4')
        if axis is not None:
            q=np.zeros(4);mujoco_axis_quat(q,axis);el.set('quat',fmt(q))

def mujoco_axis_quat(q,axis):
    """Quaternion rotating +z onto axis (cylinder long axis)."""
    a=np.asarray(axis,float);a/=np.linalg.norm(a);z=np.array([0,0,1.]);v=np.cross(z,a);s=np.linalg.norm(v);c=float(z@a)
    if s<1e-12:q[:]=[1,0,0,0] if c>0 else [0,1,0,0];return
    r=Rotation.from_rotvec(v/s*np.arctan2(s,c)).as_quat();q[:]=[r[3],r[0],r[1],r[2]]

def sample(seed=0,profile='realistic'):
    return materialize(seed,profile)
