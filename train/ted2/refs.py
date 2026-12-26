"""Whole lying-to-standing movements replayed without a break (found path, then the walk catches him) -> runs/ref_<side>.npz + film."""
import pickle, numpy as np, explore as E, exview as V, sys
m,d0=E.setup(); m.opt.enableflags|=0; tag=sys.argv[1] if len(sys.argv)>1 else "full"
A,won=pickle.load(open(f"runs/ex_{tag}_0.pkl","rb")); M=pickle.load(open(f"runs/{tag}_idx.pkl","rb")); src={s:pickle.load(open(f"runs/exg_{s}_1.pkl","rb"))[0] for s in ("front","back","left","right")}
C={}
for b in range(len(A)):
    if A[b][1]!=-9. or A[b][3]<0: continue
    P=V.path(A,b); s,j=M[P[0]]; C.setdefault(s,[]).append((src[s][j][6]+A[b][6],b,P,j))
for s in ("front","back","left","right"):
    c=sorted(C.get(s,[]),key=lambda x:x[0]); done=False; print(s,len(c),"ways; shortest",c[0][0]*.02 if c else None)
    for T,b,P,j in c[:40]:
        B=src[s]; p1=V.path(B,j); st=B[p1[0]][0]; rec=[]
        for X,p in ((B,p1),(A,P)):
            for i in p[1:]:
                for d,st in E.roll(st,[X[i][4]]*X[i][5]): rec.append((st[0].copy(),st[1].copy(),X[i][4].copy(),st[2].copy()))
        n=len(rec); err=np.abs(st[0]-A[b][0][0]).max(); ok=E.finish(st,150,rec)
        if ok:
            np.savez(f"runs/ref_{s}.npz",q=np.array([a[0] for a in rec]),v=np.array([a[1] for a in rec]),t=np.array([a[2] for a in rec]),tr=np.array([a[3] for a in rec]),n=n,start_tr=B[p1[0]][0][2]); V.film([a[0] for a in rec],f"runs/ref_{s}.mp4"); print("  unbroken stand after",round(n*.02,2),"s; replay mismatch",round(err,5),"| peak body speed",np.abs(np.array([a[1][:3] for a in rec[:n]])).max().round(2),flush=True); done=True; break
    if not done: print("  none held")
