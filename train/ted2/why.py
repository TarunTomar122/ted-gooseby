import sys, numpy as np, multiprocessing as mp, getup_exam as X
def par(seed):          # the same draws as getup_exam.run
    g=np.random.default_rng(seed); kp=g.uniform(1.,1.5); f=g.uniform(.8,1.08); damp=g.uniform(.8,1.15); fl=g.uniform(.8,1.2); com=g.uniform([-.009,-.004,-.035],[.009,.004,.002]); mass=g.uniform(.97,1.08); mu=g.uniform(.3,.7); bf=mu*g.uniform(.6,1.); sol=g.uniform(.01,.04); acc=g.uniform(38,47); vmax=g.uniform(4.1,4.9); lag=int(g.integers(2,15)); zero=np.degrees(np.abs(np.radians(g.uniform(-2,2,10)))).mean(); th=g.uniform([-1.5,-3],[1.5,1]); return dict(kp=kp,force=f,damp=damp,fric_joint=fl,comx=com[0]*1000,comz=com[2]*1000,mass=mass,foot_grip=mu,body_grip=bf,soft=sol,acc=acc,vmax=vmax,lag=lag,zero=zero,tiltx=th[0],tilty=th[1])
if __name__=="__main__":
    n=240
    with mp.get_context("spawn").Pool(10) as p: R=p.map(X.run,[(sys.argv[1],s) for s in range(n)],chunksize=4)
    ok=np.array([r[2] for r in R],float); P=[par(s) for s in range(n)]; print("success",ok.mean())
    for k in P[0]:
        v=np.array([p[k] for p in P]); q=np.quantile(v,[1/3,2/3]); print(f"{k:10s} low {ok[v<q[0]].mean():.2f} mid {ok[(v>=q[0])&(v<q[1])].mean():.2f} high {ok[v>=q[1]].mean():.2f}   ({v.min():.2f}..{v.max():.2f})")
