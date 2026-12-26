"""Flat-footed poses of V2: where is the centre of mass relative to the sole, and does anything else touch the floor?"""
import numpy as np, mujoco as mj, getup_exam as GE
m=mj.MjModel.from_xml_path("ted2_getup.xml"); d=mj.MjData(m); lo,hi=m.jnt_range[1:,0],m.jnt_range[1:,1]; balls=[g for g in range(m.ngeom) if m.geom_type[g]==2]; bod=m.geom_bodyid; fs=m.site("l_foot_site").id; res=[]
for th in np.radians(np.arange(-150,176,5)):
    for h in np.linspace(lo[2],hi[2],24):
        for k in np.linspace(lo[3],hi[3],20):
            a=-th-h-k
            if not lo[4]<=a<=hi[4]: continue
            d.qpos[:]=0; d.qpos[3]=np.cos(th/2); d.qpos[5]=np.sin(th/2); d.qpos[7:]=np.tile([0,0,h,k,a],2); mj.mj_kinematics(m,d); mj.mj_comPos(m,d); fz=d.site_xpos[fs,2]; x=(d.subtree_com[1][0]-d.site_xpos[fs,0])*1000
            z=np.array([d.geom_xpos[g,2]-.003-fz for g in balls]); nf=np.array([m.body(bod[g]).name[2:] not in ("foot","shin") for g in balls]); i=np.argmin(np.where(nf,z,9)); res.append((np.degrees(th),np.degrees(h),np.degrees(k),np.degrees(a),x,z[i]*1000,m.body(bod[balls[i]]).name, (d.subtree_com[1][2]-fz)*1000))
R=res; print(len(R)); X=np.array([[r[0],r[1],r[2],r[3],r[4],r[5],r[7]] for r in R]); n=[r[6] for r in R]
for side,sel in (("head-down, front",X[:,0]>40),("tipped back",X[:,0]<-20)):
    s=sel&(np.abs(X[:,4])<48)&(X[:,5]>0); print("==",side,"balanced poses (CoM over the sole, nothing else below the floor): lowest clearance"); o=np.argsort(np.where(s,X[:,5],1e9))[:4]
    for j in o: print("  torso %.0f hip %.0f knee %.0f ankle %.0f | CoM %+.0f mm, gap %.0f mm (%s), CoM height %.0f"%(*X[j,:6],n[j],X[j,6]))
    t=sel&(np.abs(X[:,5])<6); print("   three-point poses (feet + other part on the floor): CoM closest to the sole edge"); ov=np.abs(X[:,4])-48; o=np.argsort(np.where(t,ov,1e9))[:5]
    for j in o: print("  torso %.0f hip %.0f knee %.0f ankle %.0f | CoM %+.0f mm (%.0f outside), gap %.0f (%s), CoM height %.0f"%(*X[j,:5],ov[j],X[j,5],n[j],X[j,6]))
