"""Image/texture helpers copied from scissor_hang/randomize.py; local GPU-compatible consumer."""
from pathlib import Path
import json,zlib,hashlib,colorsys,copy
import numpy as np
import cv2,mujoco
ROOT=Path(__file__).resolve().parent
CONFIG=ROOT/'randomization.yaml'
CAMERAS=('zed_left','left_wrist','right_wrist')
def rng(seed,group,sub=0):
    return np.random.default_rng([int(seed),0x7A9E,zlib.crc32(group.encode()),int(sub)])

def _draw(group,seed,name):
 r=rng(seed,name);bounds=group.get('reject',{}).get('bounds',{})
 for attempt in range(group.get('reject',{}).get('max_attempts',1)):
  out={};flat={}
  for d in group['draws']:
   key=d['name'].split('.',1)[-1]
   if seed==0:x=copy.deepcopy(group['nominal'][d['name']])
   elif 'normal' in d:x=float(r.normal(d['normal']['mean'],d['normal']['sd']))
   elif 'halfnormal' in d:h=d['halfnormal'];x=float(h['top']+h.get('sign',-1)*abs(r.normal(0,h['sd'])))
   elif 'uniform' in d:x=float(r.uniform(*d['uniform']))
   elif 'integers' in d:x=int(r.integers(*d['integers']))
   elif 'choice' in d:x=d['choice']['options'][int(r.choice(len(d['choice']['options']),p=d['choice'].get('p')))]
   else:x=d['const']
   out[key]=x;flat[d['name']]=x
  if seed==0 or all(lo<=flat[n]<=hi for n,(lo,hi) in bounds.items()):return out
 raise RuntimeError('Unable to draw bounded group '+name)

def draw(seed,config=None,profile="realistic"):
    if int(seed)<0:raise ValueError('seed must be nonnegative')
    path=CONFIG if profile=='realistic' else ROOT/'randomization_wide.yaml'
    if profile not in ('realistic','wide'):raise ValueError('Unknown DR profile '+profile)
    spec=config or json.loads(path.read_text());groups={k:_draw(v,seed,k) for k,v in spec['groups'].items()}
    image={c:_draw(spec['groups']['image'],seed,'image:'+c) for c in CAMERAS}
    # Per-channel white balance uses its own substream; no other group consumes it.
    for c in CAMERAS:
        spread=abs(image[c]['white_balance']-1)
        image[c]['white_balance_rgb']=(np.array(spec.get('params',{}).get('camera_white_balance_nominal',{}).get(c,[1,1,1]))*(1+np.clip(rng(seed,'image:'+c,1).normal(0,spread/2,3),-spread,spread))).tolist() if seed else [1,1,1]
    if seed:
        for c in CAMERAS:
            for key,gain in spec.get('params',{}).get('camera_response',{}).get(c,{}).items():image[c][key]*=gain
    return {'task':'tape','profile':profile,'seed':int(seed),'groups':groups,'camera_image':image,'flat':{f'{g}.{k}':v for g,vals in groups.items() for k,v in vals.items()},'config_sha256':hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()}

def arr(el,key,default=None):return np.fromstring(el.get(key,default or ''),sep=' ')

def fmt(a):return ' '.join(format(float(x),'.17g') for x in np.asarray(a).ravel())

def setv(el,key,value):el.set(key,fmt(value))

def hsv(h,s,v):return np.array(colorsys.hsv_to_rgb(h,s,v))

def quat(R):
    q=np.zeros(4);mujoco.mju_mat2Quat(q,np.asarray(R).ravel());return q

def texture(kind,values,seed,wall=False,n=384):
    r=np.random.default_rng(seed);yy,xx=np.mgrid[:n,:n]/n
    base=hsv(values['wall_hue'] if wall else values['hue'],values['saturation'],values['wall_value'] if wall else values['value'])
    k=12*values['pattern_scale'];contrast=values['contrast']
    if kind=='grid_light':
        base=np.full(3,values['value']*.35+.62);line=((xx*k)%1<.045)|((yy*k)%1<.045)
        linec=np.array([.08,.25,.55]);img=np.where(line[:,:,None],linec,base)
    elif kind=='grid_dark':
        base=hsv(values['hue'],values['saturation']*.45,.18+values['value']*.27);line=((xx*k)%1<.04)|((yy*k)%1<.04)
        img=np.where(line[:,:,None],np.full(3,.65+.3*values['value']),base)
    elif kind in ('wood','slats'):
        base=hsv(.07+.03*values['hue'],.25+.4*values['saturation'],values['wall_value'] if wall else values['value'])
        pattern=.6+.4*np.sin(2*np.pi*(xx*20+np.sin(yy*7)))**2
        if kind=='slats':pattern=np.where((xx*14)%1<.17,.15,pattern)
        img=base*pattern[:,:,None]
    elif kind=='checker':img=base*(1-contrast*(((xx*8).astype(int)+(yy*8).astype(int))%2)[:,:,None])
    elif kind=='cloth':img=base*(.85+.15*np.sin(xx*n*2)*np.sin(yy*n*2))[:,:,None]
    elif kind in ('print','slots','dots'):
        if kind=='slots':pat=((xx*12)%1<.14)&((yy*8)%1<.65)
        elif kind=='dots':pat=((xx*12)%1-.5)**2+((yy*8)%1-.5)**2<.045
        else:pat=np.sin(xx*55+np.sin(yy*14))>.35
        img=base*(1-contrast*pat[:,:,None])
    else:img=np.ones((n,n,3))*base
    img=np.clip(img+r.normal(0,.008,(n,n,1)),0,1)
    return np.uint8(img*255)

_PHOTO=None
def camera_gain(camera):
    global _PHOTO
    if _PHOTO is None:_PHOTO=json.loads((ROOT/'realcell_photometric.json').read_text())['camera_gain_rgb']
    return np.asarray(_PHOTO.get(camera,[1,1,1]),np.float32)
def augment(rgb,log,camera,frame=0):
    # fitted per-camera response of the real cameras (realcell_photometric.json), applied to every render incl. seed 0
    g=camera_gain(camera)
    if not log['seed']:return np.uint8(np.clip(rgb.astype(np.float32)*g+.5,0,255))
    # per-episode spread of the fitted camera colour gain (the wrist cameras' white balance differs between recording days)
    g=g*np.clip(1+rng(log['seed'],'gain:'+camera,0).normal(0,.07,3),.8,1.25).astype(np.float32)
    v=log['camera_image'][camera];wide=log.get('wide')
    if wide is not None:
        from .wide_dr import widen_image;v=widen_image(v)
    k1=log['groups'].get('camera',{}).get(camera+'.k1',0.)
    if abs(k1)>1e-4:   # radial lens distortion jitter (calibration error of the real camera model)
        h,w=rgb.shape[:2];yy,xx=np.mgrid[:h,:w].astype(np.float32);f=.5*max(h,w);u=(xx-w/2)/f;vv=(yy-h/2)/f;r2=u*u+vv*vv;sc=1+k1*r2
        rgb=cv2.remap(rgb,(u*sc*f+w/2).astype(np.float32),(vv*sc*f+h/2).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
    x=np.clip(rgb.astype(np.float32)*g,0,255)/255.;x=(x-.5)*v['contrast']+.5
    # Smooth per-frame exposure plus deterministic independent sensor noise.
    phase=rng(log['seed'],'image:'+camera,4).uniform(0,2*np.pi)
    exposure=v['exposure']*(1+v['frame_exposure']*np.sin(phase+frame/10))
    x=x*np.asarray(v['white_balance_rgb'])*exposure+v['brightness']/255
    x=np.clip(x,0,1)**v['gamma'];hsvimg=cv2.cvtColor(x.astype(np.float32),cv2.COLOR_RGB2HSV);hsvimg[:,:,0]=(hsvimg[:,:,0]+v['hue_deg'])%360;hsvimg[:,:,1]=np.clip(hsvimg[:,:,1]*v['saturation'],0,1);x=cv2.cvtColor(hsvimg,cv2.COLOR_HSV2RGB)
    h,w=x.shape[:2];yy,xx=np.mgrid[:h,:w];rad=((xx-w/2)/(w/2))**2+((yy-h/2)/(h/2))**2;x*=1-v['vignette']*np.clip(rad,0,1)[:,:,None]
    if v['blur_sigma_px']>.12:x=cv2.GaussianBlur(x,(0,0),v['blur_sigma_px'])
    if wide is not None and wide.get('motion_blur_px',0)>.5:
        L=int(round(wide['motion_blur_px']*2))+1;k=np.zeros((L,L),np.float32);k[L//2,:]=1;M=cv2.getRotationMatrix2D((L/2-.5,L/2-.5),wide['motion_blur_deg'],1);k=cv2.warpAffine(k,M,(L,L));x=cv2.filter2D(x,-1,k/max(k.sum(),1e-6))
    x=x*255+rng(log['seed'],'image:'+camera,1000+int(frame)).normal(0,v['noise_dn'],x.shape)
    x=np.uint8(np.clip(x,0,255));q=int(round(v['jpeg_quality']))
    if q<100:
        ok,encoded=cv2.imencode('.jpg',cv2.cvtColor(x,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,q]);assert ok;x=cv2.cvtColor(cv2.imdecode(encoded,cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)
    return x

def realistic_texture(kind,v,seed,wall=False,n=384):
 """Neutral material textures, with no whole-wheel colours or high-frequency prints."""
 r=np.random.default_rng(seed);yy,xx=np.mgrid[:n,:2*n];xx=(xx+.5)/(2*n);yy=(yy+.5)/n
 if kind in ('wood','dark_wood','slats'):
  base=np.array([.67,.55,.40]) if kind!='dark_wood' else np.array([.34,.28,.22]);base*=v['wall_value']/.65 if wall else v['value']/.86
  # Fine, low-contrast straight grain; slats are physical-looking narrow dark seams.
  pattern=1+.025*np.sin(2*np.pi*(xx*24+np.sin(yy*4)*.15))
  if kind=='slats':pattern*=np.where((xx*12)%1<.075,.28,1.)
  im=base*pattern[:,:,None]
 elif kind=='glass':
  im=np.ones((*xx.shape,3))*np.array([.54,.57,.56]);im*=1+.025*np.cos(xx*7)[:,:,None]
 elif kind=='grid_real':
  # Real cell mat: white EVA foam tiles (1 ft, interlocking seams) with a printed 1-inch blue grid.
  # Texture spans the 1.2192 x 0.6096 m mat quad: 48 x 24 cells, 4 x 2 tiles.
  cu=(xx*48*v['pattern_scale'])%1;cv=(yy*24*v['pattern_scale'])%1;px=2*n/48;py=n/24
  w=.07*v.get('mat_line_blue',1.)  # ~1.8 mm line on 25.4 mm pitch (blue fraction of the real left-wrist view)
  a=np.clip((w/2-np.minimum(cu,1-cu))*px+.5,0,1);b=np.clip((w/2-np.minimum(cv,1-cv))*py+.5,0,1);line=np.maximum(a,b)
  base=np.array([.74,.755,.77])*v['value']/.9;  # real zed home-frame mat median (187,192,197)
  ink=np.array([.16,.33,.80])*(1.+.15*(v.get('mat_line_blue',1.)-1))
  im=base*(1-line[:,:,None])+np.clip(ink,0,1)*line[:,:,None]
  # Interlocking tile seams every 1 ft (4 x 2 tiles): thin grey line with a small square-wave jigsaw offset.
  X=xx*1.2192;Y=yy*.6096
  Xs=X+.004*np.sign(np.sin(2*np.pi*Y/.0254));du=np.abs((Xs/.3048+.5)%1-.5)*.3048
  Ys=Y+.004*np.sign(np.sin(2*np.pi*X/.0254));dv=np.abs((Ys/.3048+.5)%1-.5)*.3048
  seam=(np.minimum(du,dv)<.0006)
  im=np.where(seam[:,:,None],im*.80,im)
 elif kind in ('grid_light','grid_dark'):
  u=(xx*48*v['pattern_scale'])%1;vv=(yy*24*v['pattern_scale'])%1
  fraction=v.get('grid_line_frac',.045);a=np.clip((fraction/2-np.minimum(u,1-u))*2*n/(48*v['pattern_scale'])+.5,0,1);b=np.clip((fraction/2-np.minimum(vv,1-vv))*n/(24*v['pattern_scale'])+.5,0,1);line=np.maximum(a,b)
  if kind=='grid_light':base=np.array([.82,.82,.79])*v['value']/.86;ink=np.array([.35,.40,.53])
  else:base=np.array([.24,.27,.31])*v['value']/.86;ink=np.array([.52,.55,.61])
  im=base*(1-line[:,:,None])+ink*line[:,:,None]
 else:
  base=np.array([.82,.82,.80])*(v['wall_value']/.65 if wall else v['value']/.86);im=np.ones((*xx.shape,3))*base
  if kind=='cloth':im*=1+.012*(np.sin(xx*n*2)*np.sin(yy*n*2))[:,:,None]
 im+=r.normal(0,.003,(*xx.shape,1));return np.uint8(np.clip(im,0,1)*255)
