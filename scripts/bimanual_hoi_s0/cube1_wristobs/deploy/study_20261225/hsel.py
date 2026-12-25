import numpy as np, collections, sys; sys.path.insert(0,"../../ruler"); sys.argv=["x","none"]
P=("fc46","v42","k415","s39","x41"); allx=[]; tot=collections.Counter(); keep=[]
for n in ("mjn0","mjn1","mjn2"):
    z=np.load(n+"_mj.npz"); x=np.load(n+"_x.npy"); ok=np.stack([z["end_"+p]>=710 for p in P],1); c=collections.Counter(map(tuple,ok.astype(int))); tot+=c; good=ok[:,0]&ok[:,1]&ok[:,2]&~ok[:,3]&~ok[:,4]; half=ok[:,0]&ok[:,1]&ok[:,2]&(~ok[:,3]|~ok[:,4]); print(n,"fc46 v42 k415 s39 x41 patterns",c.most_common(6),"| as on the robot:",good.sum(),"| one of the two failures:",half.sum()); keep.append(x[good]); allx.append((x,ok))
print(P,tot.most_common(8)); K=np.concatenate(keep); print("hands with the robot pattern",K.shape); np.save("mjs_x.npy",K)
A=np.concatenate([a for a,_ in allx]); s=A.std(0)+1e-9; d=(K.mean(0)-A.mean(0))/s; j=np.argsort(-np.abs(d))[:10]; print("unknowns that differ most (index, shift in spreads)",[(int(i),round(float(d[i]),2)) for i in j])
