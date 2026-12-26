"""Start states along the way up that explore.py found (floor -> half-kneel -> standing), both mirror images. -> getup_bank3.npz"""
import pickle, glob, numpy as np, mujoco as mj, explore as E
g=np.random.default_rng(0); MIR=np.r_[5:10,0:5]; SG=E.SG
def mir(q,v):
    q=q.copy(); v=v.copy(); q[1]*=-1; q[4]*=-1; q[6]*=-1; q[7:]=q[7:][MIR]*SG; v[1]*=-1; v[3]*=-1; v[5]*=-1; v[6:]=v[6:][MIR]*SG; return q,v
X=[]
def take(f,n,tau):
    A,_=pickle.load(open(f,"rb")); A=[a for a in A if -9<a[1]<5]; p=np.array([a[1] for a in A]); top=np.sort(p)[-20:].mean(); w=np.exp(np.minimum(p-top,0)/tau); w/=w.sum(); 
    for i in g.choice(len(A),n,p=w):
        q,v=A[i][0][0],A[i][0][1]; q=q.copy(); q[:2]=0; X.append(np.r_[mir(q,v) if g.random()<.5 else (q,v)] if 0 else np.concatenate(mir(q,v) if g.random()<.5 else (q,v)))
    print(f,len(A),"best",p.max().round(2))
take("runs/ex_lunge_0.pkl",10000,.8); take("runs/ex_fend_0.pkl",9000,.8)
for f in sorted(glob.glob("runs/exg_*.pkl")):
    if "lunge" not in f: take(f,5000,.6)
NE=[]
for f in ("lunge","fend","aend"):
    A,_=pickle.load(open(f"runs/ex_{f}_0.pkl","rb")); A=[a for a in A if .9<a[1]<5 and a[0][0][2]>.1 and np.abs(a[0][1]).max()<9 and abs(a[0][1][2])<.35]; print(f,"near",len(A))
    for i in g.choice(len(A),8000): q,v=A[i][0][0].copy(),A[i][0][1]; q[:2]=0; NE.append(np.concatenate(mir(q,v) if g.random()<.5 else (q,v)))
for q,h in pickle.load(open("runs/lunge.pkl","rb"))*600: q=q.copy(); q[:2]=0; q[7:]+=g.normal(0,.02,10); v=np.zeros(16); NE.append(np.concatenate(mir(q,v) if g.random()<.5 else (q,v)))
x=np.array(X,np.float32); x=x[np.abs(x[:,17:]).max(1)<15]
L=pickle.load(open("runs/lunge.pkl","rb")); K=[]
for q,h in L:
    for a in (q,mir(q,np.zeros(16))[0]): R=np.zeros(9); mj.mju_quat2Mat(R,a[3:7]); K.append(np.r_[R.reshape(3,3)[2]*1.5,a[2]/.04,.6*a[7:]])
np.savez("getup_bank3.npz",x=x,near=np.array(NE,np.float32),kneel=np.array(K,np.float32)); print(x.shape,len(K))
