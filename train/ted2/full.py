"""Join: best half-kneels reached from each lying side -> starts for the second half. runs/full_<side>.pkl"""
import pickle,numpy as np,os
for s in ("front","back","left","right"):
    S=[];M=[]
    for v in (0,1):
        f=f"runs/exg_{s}_{v}.pkl"
        if not os.path.exists(f): continue
        A,_=pickle.load(open(f,"rb")); o=sorted((i for i in range(len(A)) if -9<A[i][1]<5 and A[i][3]>=0),key=lambda i:-A[i][1]+.05*A[i][6]*.02)[:80:2]
        S+=[(A[i][0][0],A[i][0]) for i in o]; M+=[(f,i) for i in o]
    pickle.dump(S,open(f"runs/full_{s}.pkl","wb")); pickle.dump(M,open(f"runs/full_{s}_idx.pkl","wb")); print(s,len(S))
