import sys, getup_exam as X, multiprocessing as mp, numpy as np
def go(a): X.LOST={}; r=X.run(a); return a[1],r[0],r[2],X.LOST.get(a[1])
if __name__=="__main__":
    with mp.get_context("spawn").Pool(10) as p: R=p.map(go,[(sys.argv[1],s) for s in range(80)])
    n=np.load(sys.argv[1])["rn"]; print("length",n)
    for i,w in enumerate(("front","back","left","right")): print(w,"lost at",sorted((r[3] if r[3] else ("-", "ok" if r[2] else "end")) for r in R if r[1]==w and r[3]),"not lost",sum(r[3] is None for r in R if r[1]==w))
