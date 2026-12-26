import numpy as np, mujoco as mj, getup_exam as X
a=X.model(); b=mj.MjModel.from_xml_path("ted2_getup.xml"); da,db=mj.MjData(a),mj.MjData(b); g=np.random.default_rng(0); nm=[a.body(i).name for i in range(a.nbody)]
def verts(m,i):
    out=[]
    for k in range(m.ngeom):
        if m.geom_bodyid[k]!=i or not (m.geom_contype[k] or m.geom_conaffinity[k]): continue
        R=np.zeros(9); mj.mju_quat2Mat(R,m.geom_quat[k]); R=R.reshape(3,3); t=m.geom_type[k]
        if t==mj.mjtGeom.mjGEOM_MESH: j=m.geom_dataid[k]; v=m.mesh_vert[m.mesh_vertadr[j]:m.mesh_vertadr[j]+m.mesh_vertnum[j]]; r=0
        elif t==mj.mjtGeom.mjGEOM_BOX: v=np.array([(x,y,z) for x in(-1,1) for y in(-1,1) for z in(-1,1)])*m.geom_size[k]; r=0
        elif t==mj.mjtGeom.mjGEOM_SPHERE: v=np.zeros((1,3)); r=m.geom_size[k,0]
        else: continue
        out.append((v@R.T+m.geom_pos[k],r))
    return out
U=g.normal(size=(4000,3)); U/=np.linalg.norm(U,axis=1)[:,None]
for i in range(1,a.nbody):
    def sup(vs): return np.max([ (v@U.T).max(0)+r for v,r in vs],0) if vs else None
    A,B=sup(verts(a,i)),sup(verts(b,b.body(nm[i]).id))
    if A is None or B is None: print(nm[i],"missing",A is None,B is None); continue
    d=(B-A)*1000; print(f"{nm[i]:16s} balls minus real outline mm: mean {d.mean():.1f}, worst inside {d.min():.1f}, worst outside {d.max():.1f}")
