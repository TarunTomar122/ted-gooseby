import numpy as np, mujoco as mj, pickle, explore as E, gsearch as G
m,d=E.setup(); z=np.load("runs/lunge.npz"); out=[]
for q,c in zip(z["q"],z["c"]):
    if c>4: continue
    d.qpos[:]=0; d.qpos[3]=1; d.qpos[2]=.3; d.qpos[7:]=q; mj.mj_forward(m,d); f=E.C["f"][0]; R=d.site_xmat[f].reshape(3,3).T; w=np.zeros(4); mj.mju_mat2Quat(w,R.flatten()); d.qpos[3:7]=w; mj.mj_forward(m,d); d.qpos[2]-=d.site_xpos[f,2]-.002; s=(d.qpos.copy(),np.zeros(16),q,q.copy(),np.zeros(10)); d.qvel[:]=0
    u0=(R)[2,2]
    for d2,st in E.roll(s,[q]*60): pass
    ft=E.feat(d2); touch={m.body(m.geom_bodyid[k.geom[1]]).name for k in d2.contact[:d2.ncon]}
    if np.abs(st[1]).max()<.1 and ft[4]>=1 and ft[2]>.5 and (touch-{"l_foot","r_foot"}): out.append((st[0],q,ft[2],st[0][2],touch))
print(len(out),"stable of",(z["c"]<4).sum()); [print(round(o[2],2),round(o[3]*1000),o[4],np.degrees(o[1]).round().astype(int)) for o in out[:12]]
pickle.dump([(o[0],o[1]) for o in out],open("runs/lunge.pkl","wb"))
