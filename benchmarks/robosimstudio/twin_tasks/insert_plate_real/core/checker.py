"""Success predicate for insert_plate_real, from the actual drawn rack and plate (never nominal constants).

Inserted = the plate stands in the rack: its disc plane is within 35 deg of vertical and roughly across the rails
(disc normal within 45 deg of the rail axis), its centre lies above the rack footprint between the rails' outer
faces, its lowest rim point is within 30 mm of the rail tops, it touches the rack and not the box stack or a gripper,
and plate and rack are at rest (plate < 10 mm/s, < 0.1 rad/s). The .task holds it for 0.5 s."""
import numpy as np,mujoco

class InsertChecker:
    def __init__(self,m,draws):
        self.m=m;self.draws=draws;g=draws['geometry'];self.g=g
        self.plate=m.body('insert_plate').id;self.rack=m.body('insert_holder').id
        self.rack_geoms={i for i in range(m.ngeom) if m.geom_bodyid[i]==self.rack}
        self.plate_geoms={i for i in range(m.ngeom) if m.geom_bodyid[i]==self.plate}
        self.box_geoms={i for i in range(m.ngeom) if m.geom(i).name.startswith('boxes')}
        self.hand_geoms={i for i in range(m.ngeom) if m.body(m.geom_bodyid[i]).name.split('_')[0] in ('left','right') and any(k in m.body(m.geom_bodyid[i]).name for k in ('tip','gripper','link6'))}
    def evaluate(self,d):
        m,g=self.m,self.g;Rr=d.xmat[self.rack].reshape(3,3);Rp=d.xmat[self.plate].reshape(3,3)
        c=Rr.T@(d.xpos[self.plate]-d.xpos[self.rack]);n=Rp[:,2]
        rail_top=2*g['rail_half'][2];r=g['plate_radius']
        vertical_dev=float(np.degrees(np.arcsin(min(1.,abs(n@Rr[:,2])))))     # 0 = disc plane vertical
        across=float(np.degrees(np.arccos(min(1.,abs(n@Rr[:,0])))))            # 0 = disc normal along the rails
        # lowest rim point of the disc, in the rack frame
        u=Rp[:,0]*0;zw=Rr[:,2];v=zw-(zw@n)*n;nv=np.linalg.norm(v);low=d.xpos[self.plate]-(v/nv)*r if nv>1e-6 else d.xpos[self.plate]
        low_h=float((Rr.T@(low-d.xpos[self.rack]))[2]-rail_top)
        half_x=g['rail_half'][0];half_y=abs(g['rail_y'][1])+g['rail_half'][1]
        contacts={'rack':False,'boxes':False,'hand':False}
        for con in d.contact[:d.ncon]:
            a,b=int(con.geom1),int(con.geom2)
            for x,y in ((a,b),(b,a)):
                if x in self.plate_geoms:
                    if y in self.rack_geoms:contacts['rack']=True
                    if y in self.box_geoms:contacts['boxes']=True
                    if y in self.hand_geoms:contacts['hand']=True
        speed=float(np.linalg.norm(d.cvel[self.plate,3:]));spin=float(np.linalg.norm(d.cvel[self.plate,:3]))
        inside=bool(vertical_dev<35 and across<45 and abs(c[0])<half_x and abs(c[1])<half_y and low_h<.03 and contacts['rack'] and not contacts['boxes'])
        rest=speed<.01 and spin<.1
        return dict(success=bool(inside and rest and not contacts['hand']),inside=inside,at_rest=bool(rest),vertical_dev_deg=vertical_dev,
                    across_deg=across,plate_in_rack=c.tolist(),low_rim_above_rails_m=low_h,touch_rack=contacts['rack'],touch_boxes=contacts['boxes'],
                    touch_hand=contacts['hand'],plate_speed=speed,plate_spin=spin)
