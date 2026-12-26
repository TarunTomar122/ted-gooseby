"""Pick the found way up that survives changed bodies best, replayed blind (the walk catches him at the end). python pick.py side -> runs/ref_<side>.npz, film"""
import pickle, numpy as np, mujoco as mj, multiprocessing as mp, explore as E, exview as V, sys
B0={}
def body(seed):
    m,d=E.setup()
    if not B0: B0.update(f=m.geom_friction.copy(),ip=m.body_ipos.copy(),ms=m.body_mass.copy(),kp=m.actuator_gainprm[:,0].copy(),fr=m.actuator_forcerange.copy())
    m.geom_friction[:]=B0["f"]; m.body_ipos[:]=B0["ip"]; m.body_mass[:]=B0["ms"]; k=B0["kp"].copy(); fr=B0["fr"].copy()
    if seed:
        g=np.random.default_rng(seed); m.geom_friction[:,0]=B0["f"][:,0]*g.uniform(.8,1.5); m.body_ipos[1]+=g.uniform([-.006,-.003,-.02],[.006,.003,.004]); m.body_mass[:]*=g.uniform(.97,1.06); k*=g.uniform(.85,1.15); fr*=g.uniform(.9,1.08)
    m.actuator_gainprm[:,0]=k; m.actuator_biasprm[:,1]=-k; m.actuator_forcerange[:]=fr
def go(a):
    s0,segs,seed=a; body(seed); g=np.random.default_rng(seed+7); st=tuple(x.copy() for x in s0); rec=[]
    if seed: st[0][7:]+=g.normal(0,.02,10)
    best=0
    for t,n,*w in segs:
        if seed==0 and w: st=tuple(x.copy() for x in w[0])          # paths found on another machine: rejoin at every stored state
        for d,st in E.roll(st,[t]*n): rec.append((st[0].copy(),st[1].copy(),t.copy(),st[2].copy(),np.abs(d.actuator_force).max()))
    n=len(rec); ok=E.finish(st,150,rec); q=st[0]; return ok,n,(rec if seed==0 else None),(1-2*(q[4]**2+q[5]**2))+q[2]*4
def hit(Q): import selfhit; return selfhit.deep(Q,3)[1].min()
if __name__=="__main__":
    with mp.get_context("spawn").Pool(10) as pool:
        E.setup()
        for s in sys.argv[1:]:
            A,_=pickle.load(open(f"runs/ex_full_{s}_0.pkl","rb")); M=pickle.load(open(f"runs/full_{s}_idx.pkl","rb")); src={}; C=[]
            for b in range(len(A)):
                if A[b][1]!=-9. or A[b][3]<0: continue
                P=V.path(A,b); f,j=M[P[0]]; X=src.setdefault(f,pickle.load(open(f,"rb"))[0] if f not in src else None) if f not in src else src[f]; p1=V.path(X,j); segs=[(X[i][4],X[i][5],X[X[i][3]][0]) for i in p1[1:]]+[(A[i][4],A[i][5],A[A[i][3]][0]) for i in P[1:]]; C.append((sum(n for _,n,_w in segs),X[p1[0]][0],segs))
            C.sort(key=lambda c:c[0]); C=C[::max(1,len(C)//400)]; r=pool.map(go,[(c[1],c[2],0) for c in C],chunksize=4); keep=[i for i in range(len(C)) if r[i][0]]; h=pool.map(hit,[np.array([a[0] for a in r[i][2]]) for i in keep],chunksize=2); print("  clean of self-hits:",sum(x>-.003 for x in h),"of",len(h),flush=True); keep=[i for i,x in zip(keep,h) if x>-.003]; print(s,len(C),"tried, unbroken:",len(keep),flush=True)
            keep=keep[:110]; R=pool.map(go,[(C[i][1],C[i][2],k) for i in keep for k in range(1,13)],chunksize=6); sc=np.array([x[0] for x in R]).reshape(-1,12).mean(1); so=np.array([x[3] for x in R]).reshape(-1,12).mean(1); T=np.array([C[i][0] for i in keep])*.02
            o=np.argsort(-(sc+.3*so-.03*T)); print("  blind success on changed bodies:",[(round(sc[i],2),round(T[i],1)) for i in o[:6]],flush=True)
            for z,i in enumerate(o[:3]):
                rec=r[keep[i]][2]; np.savez(f"runs/cref_{s}{z or ''}.npz",q=np.array([a[0] for a in rec]),v=np.array([a[1] for a in rec]),t=np.array([a[2] for a in rec]),tr=np.array([a[3] for a in rec]),n=r[keep[i]][1],start_tr=C[keep[i]][1][2])
            rec=r[keep[o[0]]][2]; print("  peak torque",max(a[4] for a in rec[:-150]),"speed",np.abs([a[1][:3] for a in rec]).max().round(2)); V.film([a[0] for a in rec],f"runs/ref_{s}.mp4")
