import sys, exam as X, numpy as np, multiprocessing as mp
def go(a):
    n,s,push=a; P=X.load_policy(f"{X.R}/policies/{n}/policy.npz"); tw=X.make(P,s); P.reset(P.default); g=np.random.default_rng(s); H=[]; N=int((P.script[:,0].sum()+2)/.02); y=tw.yaw(); acc=0; p0=tw.xy(); f=[]
    for k in range(N):
        if push and k%120==80: tw.set_push(g.normal(0,1,2)*push*tw.mass*.7)
        o=tw.observe(); H.append(o); tw.step(P.step(o["gyro"],o["grav"],np.zeros(3),o["q"],H[max(0,len(H)-2)]["qd"])); d=(tw.yaw()-y+np.pi)%(2*np.pi)-np.pi; y=tw.yaw(); acc+=d
        if not tw.upright(): return 1,0,0
    return 0,np.degrees(acc),np.linalg.norm(tw.xy()-p0)*100
if __name__=="__main__":
    with mp.get_context("spawn").Pool(10) as p:
        for n in sys.argv[1:]:
            for push in (0,.15): r=np.array(p.map(go,[(n,s,push) for s in range(48)])); ok=r[r[:,0]==0]; print(n,"shoves" if push else "plain ","falls",int(r[:,0].sum()),"/48  turned",np.median(ok[:,1]).round(),"deg (spread",np.std(ok[:,1]).round(1),") ended",np.median(ok[:,2]).round(1),"cm away")
