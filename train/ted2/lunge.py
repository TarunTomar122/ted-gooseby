"""Asymmetric static search: one sole flat with the CoM over it while another part (not a foot sole) is on the floor -> no tipping jump needed."""
import numpy as np, mujoco as mj, multiprocessing as mp
import gsearch as G
LO,HI=G.LO,G.HI
def go(seed):
    m=mj.MjModel.from_xml_path("ted2_getup.xml"); d=mj.MjData(m); g=np.random.default_rng(seed); balls=np.array([i for i in range(m.ngeom) if m.geom_type[i]==2]); bod=m.geom_bodyid[balls]; lf=m.body("l_foot").id; rf=m.body("r_foot").id; fs=m.site("l_foot_site").id; out=[]; r=m.geom_size[balls,0]
    fb=m.geom("r_foot_col").id; sz=m.geom_size[m.geom("l_foot_col").id]; best=None; T0=[]
    C8=np.array([(a,b_,-1) for a in(-1,1) for b_ in(-1,1)],float); fa=m.geom("l_foot_col").id; hv=(bod!=lf)&(bod!=rf)&(bod!=m.body("l_shin").id); of=bod==rf
    def ev(q):
        d.qpos[:]=0; d.qpos[3]=1; d.qpos[7:]=q; mj.mj_kinematics(m,d); mj.mj_comPos(m,d); R=d.site_xmat[fs].reshape(3,3); p=d.site_xpos[fs]
        c=R.T@(d.subtree_com[1]-p); W=(d.geom_xpos[balls]-p)@R; hz=np.where(hv,W[:,2]-r,9.); Rb=d.geom_xmat[fb].reshape(3,3); B=(d.geom_xpos[fb]+(C8*m.geom_size[fb])@Rb.T-p)@R; A=(d.geom_xpos[fa]+(C8*m.geom_size[fa])@d.geom_xmat[fa].reshape(3,3).T-p)@R
        zc=min(B[:,2].min(),(np.where(of,W[:,2]-r,9.)).min()); P=np.r_[A[:,:2],B[B[:,2]<.004][:,:2]]; j=int(np.argmin(hz)); y=c[:2]
        # distance to hull by support directions
        an=np.linspace(0,2*np.pi,48,endpoint=False); U=np.c_[np.cos(an),np.sin(an)]; out_=max(((U@y)-(P@U.T).max(0)).max(),0); up=(R.T@d.xmat[1].reshape(3,3))[2,2]; return out_*1000,hz[j]*1000,zc*1000,int(bod[j]),up,c*1000
    # hill-climb: outside distance + |gap| so that a knee/torso/hip touches
    for tr in range(100):
        q=LO+g.random(10)*(HI-LO); want=(None,"body")[1]
        def cost(e): return e[0]+1.0*max(min(e[1],99),0)+4*max(-e[1],0)+3*max(-e[2],0)
        e=ev(q); c=cost(e); s=.5
        for it in range(700):
            q2=np.clip(q+g.normal(0,s,10)*(HI-LO)*.3*(g.random(10)<.4),LO,HI); e2=ev(q2); c2=cost(e2)
            if c2<c: q,e,c=q2,e2,c2; s=min(s*1.2,.8)
            else: s=max(s*.97,.01)
        out.append((c,q,e))
    return out
if __name__=="__main__":
    m=mj.MjModel.from_xml_path("ted2_getup.xml")
    with mp.get_context("spawn").Pool(10) as p: R=sum(p.map(go,range(40)),[])
    R.sort(key=lambda r:r[0]); seen=0
    print("cost = outside mm + gap mm; share with cost<3:",np.mean([r[0]<3 for r in R]))
    for r in R[:12]+R[300:304]+R[1200:1204]: print(f"{r[0]:.1f} outside {r[2][0]:.0f} gap {r[2][1]:.0f} other foot {r[2][2]:.0f} touch {m.body(r[2][3]).name} up {r[2][4]:.2f} com {np.round(r[2][5]).astype(int)}", np.degrees(r[1]).round().astype(int))
    np.savez("runs/lunge.npz",q=np.array([r[1] for r in R]),c=np.array([r[0] for r in R]))
