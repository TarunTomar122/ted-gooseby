import exam as X, numpy as np, multiprocessing as mp
def go(a):
    s,push=a; P=X.load_policy(f"{X.R}/policies/v2_hello/policy.npz"); tw=X.make(P,s); P.reset(P.default); g=np.random.default_rng(s); H=[]; p0=tw.xy(); y0=tw.yaw(); cl=[]; le=[]; tg=[]; T=[None]*3; pw=None; parts=[]
    for k in range(1350):
        if push and k%100==60: tw.set_push(g.normal(0,1,2)*push*tw.mass*.7)
        o=tw.observe(); H.append(o); t=P.step(o["gyro"],o["grav"],np.zeros(3),o["q"],H[max(0,len(H)-2)]["qd"]); tg.append(t); tw.step(t); cl.append(tw.clearance()*1000); le.append(np.degrees(np.arcsin(-tw.d.xmat[tw.torso].reshape(3,3)[2][0]))); parts.append(P.part)
        if P.part==0 and T[0] is None: T[0]=k*.02; pw=tw.xy(); yw=np.degrees(abs((tw.yaw()-y0+np.pi)%(2*np.pi)-np.pi))
        if P.part==1 and T[1] is None: T[1]=k*.02
        if not tw.upright(): return 1,k*.02,P.part,0,0,0,0,0,0
    c=np.array(cl)[:int(T[0]/.02)+5]; n=sum(int(((c[1:,j]>4)&(c[:-1,j]<=4)).sum()) for j in (0,1)); return 0,T[0],T[1],n,np.linalg.norm(pw-p0)*100,max(le),np.abs(np.diff(tg,axis=0)).max()/.02,yw,0
if __name__=="__main__":
    with mp.get_context("spawn").Pool(10) as p:
        for push in (0,.15): r=np.array(p.map(go,[(s,push) for s in range(48)]),float); ok=r[r[:,0]==0]; print("shoves" if push else "plain","falls",int(r[:,0].sum()),"/48 (time, part)",r[r[:,0]==1,1:3].tolist(),"| bow at %.1f s, taps at %.1f s, steps %.0f (%d-%d), forward %.0f cm, off course %.0f deg, bow leans %.0f, fastest target %.1f rad/s"%(np.median(ok[:,1]),np.median(ok[:,2]),np.median(ok[:,3]),ok[:,3].min(),ok[:,3].max(),np.median(ok[:,4]),np.median(ok[:,7]),np.median(ok[:,5]),ok[:,6].max()))
