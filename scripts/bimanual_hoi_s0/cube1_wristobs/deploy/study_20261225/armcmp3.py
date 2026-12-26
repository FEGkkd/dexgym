# arm error at the 4.8 s reversal: the controller's joint command (from the replay in the simulation) against the ROBOT's joints and against the simulated ones
import numpy as np, os, sys
W="/DATA/dexgym/wristobs/"; A=W+"code/artifacts/cube_new1/sim2sim/armrep3/"; F=W+"tmp/flip/runs/"
NAME={"1310":"fc46","1312":"fc46","1313":"fc46","1314":"fc46","1316":"fc46","1317":"fc46","1425":"k4_15","1426":"k4_15 STOP","1427":"k4_15 STOP","1429":"k4_15","1801":"k6_20 STOP","1802":"k6_20 STOP","1835":"k6_20 6deg"}
for r in sorted(os.listdir(A)):
    try: a=np.degrees(np.load(A+r+"/arms.npy")); p=np.load(A+r+"/path.npy")
    except Exception as e: continue
    d=F+r+"/"; q=np.degrees(np.load(d+"joints.npy")[:,:14]); n=min(int((np.load(d+"info.npy")[:,0]>0).sum()),len(p)); T=5
    c,s=a[:,:14],a[:,14:28]; m=min(n,len(c)//T); cs=c[:m*T:T]; ss=s[:m*T:T]; q=q[:m]
    # best shift of the real joints against the command = lag
    best=min(((np.sqrt(((np.stack([np.interp(np.arange(m)*.02-L,np.arange(len(c))*.004,c[:,j]) for j in range(7,14)],1)-q[:,7:14])[20:]**2).mean()),L) for L in np.arange(.03,.16,.005)))
    bests=min(((np.sqrt(((np.stack([np.interp(np.arange(m)*.02-L,np.arange(len(c))*.004,c[:,j]) for j in range(7,14)],1)-ss[:,7:14])[20:]**2).mean()),L) for L in np.arange(.03,.16,.005)))
    er=cs-q; es=cs-ss; w=slice(225,min(m,250)); mx=np.abs(er[25:]).max(1); kk=mx.argmax()+25; print("whole run: largest arm error %.2f at %.2f s (%s%d), ticks over 5 deg %d"%(mx.max(),kk*.02,"LR"[np.abs(er[kk]).argmax()//7],np.abs(er[kk]).argmax()%7+1,(mx>5).sum())); k=np.abs(er[w,7:14]).max(1).argmax()+225; j=np.abs(er[k,7:14]).argmax(); ks=np.abs(es[w,7:14]).max(1).argmax()+225
    print(r[9:],NAME.get(r[9:13],"").ljust(10),"n",m,"| right arm lag ms robot %.0f sim %.0f"%(best[1]*1e3,bests[1]*1e3),"| 4.5-5 s max err robot %.2f (R%d at %.2f s) sim %.2f"%(np.abs(er[k,7:14]).max(),j+1,k*.02,np.abs(es[ks,7:14]).max()),"| R5 err robot"," ".join("%5.1f"%x for x in er[230:min(m,248):2,11]),"| sim"," ".join("%5.1f"%x for x in es[230:min(m,248):2,11]))
