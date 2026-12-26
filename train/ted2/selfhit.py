"""How deep do Ted's own parts go into each other during a movement? (legs vs legs, legs vs torso)"""
import sys, numpy as np, mujoco as mj, getup_exam as X, multiprocessing as mp
m=X.model(); nb=lambda i:m.body(m.geom_bodyid[i]).name
G=[i for i in range(m.ngeom) if m.geom_type[i]==mj.mjtGeom.mjGEOM_MESH and not m.geom(i).name.endswith("_col") and m.geom_contype[i]]
par=m.body_parentid
def far(a,b):
    A,B=m.geom_bodyid[a],m.geom_bodyid[b]
    if A==B or par[A]==B or par[B]==A: return False
    x,y=nb(a),nb(b); return (x[0]!=y[0]) or not x[:2]==y[:2] or abs(A-B)>2
P=[(a,b) for k,a in enumerate(G) for b in G[k+1:] if far(a,b)]
def deep(Q,step=3):
    d=mj.MjData(m); W={}; ft=np.zeros(6); per=[]
    for q in Q[::step]:
        d.qpos[:]=q; mj.mj_kinematics(m,d); w=0
        for a,b in P:
            if np.linalg.norm(d.geom_xpos[a]-d.geom_xpos[b])>m.geom_rbound[a]+m.geom_rbound[b]: continue
            x=mj.mj_geomDistance(m,d,a,b,.01,ft)
            if x<0: k=(nb(a),nb(b)); W[k]=min(W.get(k,0),x); w=min(w,x)
        per.append(w)
    return W,np.array(per)
def roll(a): f=[]; r=X.run(a,f); W,per=deep(f); return r[0],r[2],W,per.min(),(per<-.004).mean()
if __name__=="__main__":
    d=mj.MjData(m); d.qpos[3]=1; d.qpos[7:]=X.DE; print("standing:", {k:round(v*1000,1) for k,v in deep([d.qpos.copy()])[0].items()}, "pairs",len(P))
    if sys.argv[1]=="ref":
        for s in ("front","back","left","right"): W,per=deep(np.load(f"ref_{s}.npz")["q"],2); print(s,{k:round(v*1000,1) for k,v in W.items() if v<-.002},"share of time >4 mm",(per<-.004).mean().round(2))
    else:
        with mp.get_context("spawn").Pool(10) as p: R=p.map(roll,[(sys.argv[1],s) for s in range(40)])
        for w in ("front","back","left","right"):
            r=[x for x in R if x[0]==w]; W={}
            for x in r:
                for k,v in x[2].items(): W.setdefault(k,[]).append(v*1000)
            print(w,"median worst overlap %.1f mm, time over 4 mm %.0f%%"%(np.median([x[3] for x in r])*1000,100*np.mean([x[4] for x in r])),{k:(len(v),round(min(v),1)) for k,v in sorted(W.items(),key=lambda t:min(t[1]))[:6]})
