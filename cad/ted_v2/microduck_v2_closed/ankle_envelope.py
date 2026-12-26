"""Swept x-z envelope (foot frame) of the ankle servo + shin + knee servo over the ankle range (+-2 deg), all knee angles
irrelevant (shin rigid to ankle servo). Writes ankle_envelope.wkt, read by design.part_foot (run after a build that changed the shin or servo pose)."""
import sys; sys.path.insert(0,'.')
import numpy as np, clearance as C, design as V, json
from shapely.geometry import Polygon, MultiPoint
from shapely.ops import unary_union
A=C.Assembly()
bf=A.body['l_ankle']; org=np.array(V.JOINT_PT['ankle'],float)
polys=[]
for nm in ('l_ankle_servo','l_knee'):
    m=A.meshes[nm]; b=A.body[nm]
    T=np.asarray(m.vertices)[np.asarray(m.faces)]
    for a in np.arange(V.LIMITS['ankle'][0]-2, V.LIMITS['ankle'][1]+2.01, 1.0):
        A.place(C.pose(np.array([0,0,0,0,a])))
        R=A.d.xmat[b].reshape(3,3); P=A.d.xpos[b]*1000; Rf=A.d.xmat[bf].reshape(3,3); Pf=A.d.xpos[bf]*1000
        W=((T.reshape(-1,3)@R.T+P)-Pf)@Rf+org
        W=W.reshape(-1,3,3)
        k=(np.abs(W[:,:,1]-V.YL).min(1)<V.W) & (W[:,:,2].min(1)<V.Z_A+30)
        tri=[Polygon(t[:,[0,2]]).buffer(0) for t in W[k]]
        tri=[t for t in tri if t.area>1e-6]
        if tri: polys.append(unary_union(tri))
env=unary_union(polys)
print(env.bounds, env.area)
import shapely
open('ankle_envelope.wkt','w').write(env.wkt)
