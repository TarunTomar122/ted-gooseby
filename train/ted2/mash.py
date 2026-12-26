# key-mash: random changes of command every 0.6-2 s for 20 s, with shoves
import sys; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[2]) + "/train/ted2"); import exam as X, numpy as np, multiprocessing as mp
def go(s):
    P=X.load_policy(str(__import__("pathlib").Path(__file__).resolve().parents[2]) + "/policies/v2_walk/policy.npz"); tw=X.make(P,s); P.reset(P.default); g=np.random.default_rng(s); H=[]; nx=25; c=np.zeros(3)
    for k in range(1000):
        if k==nx: c=np.array([(.08,0,0),(-.05,0,0),(0,0,.6),(0,0,-.6),(.08,0,.6),(.08,0,-.6),(0,0,0)][g.integers(7)],float); nx=k+int(g.integers(30,100))
        if k%150==70: tw.set_push(g.normal(0,1,2)*.15*tw.mass*.7)
        o=tw.observe(); H.append(o); tw.step(P.step(o["gyro"],o["grav"],c,o["q"],H[max(0,len(H)-2)]["qd"]))
        if not tw.upright(): return k*.02
    return 0
if __name__=="__main__":
    with mp.get_context("spawn").Pool(10) as p: r=p.map(go,range(100,160)); print("mash falls",sum(x>0 for x in r),"/60",[x for x in r if x])
