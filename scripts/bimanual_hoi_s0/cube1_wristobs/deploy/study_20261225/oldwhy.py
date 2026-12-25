# what in the old exam goes with a loss, per policy: medians of each drawn quantity in lost and finished runs
import json,sys,numpy as np
B="/DATA/dexgym/wristobs/code/artifacts/cube_new1/sim2sim/"
def flat(r,p=""):
    o={}
    for k,v in r.items():
        if isinstance(v,bool): continue
        if isinstance(v,(int,float)): o[p+k]=float(v)
        elif isinstance(v,dict): o.update(flat(v,p+k+"."))
        elif isinstance(v,list) and v and all(isinstance(x,(int,float)) for x in v): o[p+k+".mean"]=float(np.mean(v)); o[p+k+".min"]=float(np.min(v)); o[p+k+".absmax"]=float(np.abs(v).max())
    return o
for n in sys.argv[1:]:
    X=[];y=[];t=[]
    for g in ("0.7","1"):
        for z in ("32","40"):
            for r in json.load(open(B+f"{n}_x{g}_{z}/stick.json")): X.append(flat(r)); y.append(r["result"]=="end"); t.append(r.get("lost_s",r.get("t",None)))
    y=np.array(y); K=[k for k in X[0] if all(k in x for x in X)]; M=np.array([[x[k] for k in K] for x in X]); s=M.std(0); ok=s>1e-9; d=(M[~y].mean(0)-M[y].mean(0))/np.where(ok,s,1); o=[i for i in np.argsort(-abs(d)) if ok[i]][:9]
    print(n,"%d/%d"%(y.sum(),len(y)),"| lost minus finished in sd:",", ".join("%s %.2f (%.3g vs %.3g)"%(K[i],d[i],M[~y][:,i].mean(),M[y][:,i].mean()) for i in o))
r=json.load(open(B+f"{sys.argv[1]}_x1_32/stick.json"))[0]; print("fields",{k:(v if not isinstance(v,(list,dict)) else type(v).__name__) for k,v in r.items()})
