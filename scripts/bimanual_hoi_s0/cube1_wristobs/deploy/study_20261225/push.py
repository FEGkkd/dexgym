# push.py: which joints make a finger's summed load larger in the training than on the robot?  median |load| per joint type (1 root bend, 2 sideways, 3 middle, 4 tip) and its share that is constant over a phase
import numpy as np; W="/DATA/dexgym/wristobs/tmp/"; z=np.load(W+"ruler/robot.npz"); K=np.arange(141)*5/50; WIN=((2,4.8),(4.8,8),(8,10),(10,11.4),(11.4,13.8))
def g(X):
    X=np.asarray(X,float)[:,:141].copy(); X[X[...,12]<.5]=np.nan; L=X[...,13:].reshape(len(X),141,10,4); a=[];c=[];v=[]
    for A,B in WIN: w=(K>=A)&(K<B); l=L[:,w]; a.append(np.nanmean(np.abs(l),1)); m=np.nanmean(l,1); c.append(np.abs(m)); v.append(np.nanstd(l,1))
    return [np.nanmedian(np.stack(q),axis=(0,1,2)).round(2).tolist() for q in (a,c,v)]
S={"robot fc46":z["rec"][z["policy"]=="fc_46000"],"robot k8":z["rec"][z["policy"]=="k8_22000"]}
for n in ("tr_fc_46000","tr_k8_22000","tn_fc_46000","to0_fc_46000","tq1_fc_46000","tq2_fc_46000","sl0"):
    try: c=np.load(W+"m2/c/%s.npz"%n,allow_pickle=True); S[n]=c["rec"][(c["alive"]|c["good"])][:128]
    except Exception as e: print(n,e)
S["fit msl1 fc46"]=np.load(W+"m2/c/msl1_mj.npz")["fc46"]
print("%-16s mean |load| by joint 1-4 | constant part | variation within the phase (deg)"%"")
for k,x in S.items(): print("%-16s"%k,*g(x),sep="  ")
