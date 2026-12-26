import sys, pickle, numpy as np, mujoco as mj, explore as E, imageio.v2 as io
from PIL import Image
def path(A,b):
    P=[]
    while b>=0: P.append(b); b=A[b][3]
    return P[::-1]
def replay(A,b,var=None):
    P=path(A,b); F=[]; s=A[P[0]][0]
    for i in P[1:]:
        s=A[A[i][3]][0]
        for d,st in E.roll(s,[A[i][4]]*A[i][5]): F.append((st[0].copy(),E.feat(d)[1:],[ (E.C['m'].geom(c.geom[0]).name or E.C['m'].body(E.C['m'].geom_bodyid[c.geom[0]]).name)+"/"+(E.C['m'].geom(c.geom[1]).name or E.C['m'].body(E.C['m'].geom_bodyid[c.geom[1]]).name) for c in d.contact[:d.ncon]],d.contact.dist[:d.ncon].min() if d.ncon else 0))
    return P,F
def film(F,dst,every=2):
    m=E.C['m']; m.vis.global_.offwidth=m.vis.global_.offheight=480; d=mj.MjData(m); R=mj.Renderer(m,480,480); o=mj.MjvOption(); o.geomgroup[:]=0; o.geomgroup[0]=o.geomgroup[2]=1; look=np.r_[F[0][:2],.09]; fr=[]
    for q in F[::every]:
        d.qpos[:]=q; mj.mj_forward(m,d); look[:2]+=.1*(q[:2]-look[:2]); im=[]
        for az in (180,125): c=mj.MjvCamera(); c.azimuth,c.elevation,c.distance=az,-12,.75; c.lookat[:]=look; R.update_scene(d,c,o); im.append(R.render())
        fr.append(np.concatenate(im,1))
    io.mimsave(dst,fr,fps=25,macro_block_size=4,quality=8); idx=np.linspace(0,len(fr)-1,20).astype(int); Image.fromarray(np.concatenate([np.concatenate([fr[i][::2,::2] for i in idx[j:j+4]],1) for j in range(0,20,4)],0)).save(dst.replace(".mp4",".jpg"))
if __name__=="__main__":
    E.setup(); A,won=pickle.load(open(sys.argv[1],"rb")); b=max((i for i in range(len(A)) if -9<A[i][1]<5 and A[i][3]>=0),key=lambda i:A[i][1]) if not won else next(i for i in range(len(A)) if A[i][1]==-9.)
    P,F=replay(A,b); print(len(P),"moves",len(F)*.02,"s")
    for i in range(0,len(F),4): p,u,z,n,off=F[i][1]; print(f"{i*.02:.2f}s phi {p:.2f} up {u:.2f} z {z*1000:.0f} flat {n} off {off*1000:.0f} pen {F[i][3]*1000:.1f} {sorted(set(F[i][2]))}"[:230])
    film([f[0] for f in F],sys.argv[2])
