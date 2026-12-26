# pick_msx.py [N=48]: exam hands with slipping (msx_hands.npz) from the last rounds of the fit msl: where the policies do what they did on the robot.
# robot: fc46 6 of 6, v42 6 of 6, k6 3 of 3, k8 7 of 9, s39 0 of 5.  A hand must keep fc46, v42 and lose s39; of k8 and k6 the group as a whole must come out near the robot; best misfit first.
import sys,os,numpy as np; import eki_mjs as M; E=M.E; W=M.W; N=int(sys.argv[1]) if len(sys.argv)>1 else 48; Rb=M.robot(); H=[];Q=[];O=[];np.seterr(all="ignore")
for n in ("msl1","msl2"):
    if not os.path.exists(W+n+"_mj.npz"): continue
    z=np.load(W+n+"_mj.npz"); h=dict(np.load(W+n+"_hands.npz")); q=np.sqrt(np.mean([((np.clip(E.fill(E.feats(z[k])),-E.MAX,E.MAX)-np.clip(Rb[k][0],-E.MAX,E.MAX))/Rb[k][1]).reshape(len(h["hard"]),-1).__pow__(2).mean(1) for k in Rb],0)); o=np.stack([z["end_"+k]>=710 for k in M.B],1)
    H.append(h);Q.append(q);O.append(o); print(n,"misfit median %.2f"%np.median(q),"kept",dict(zip(M.B,o.sum(0).tolist())),"of",len(q),"| hands that keep fc46 and v42 and lose s39:",int((o[:,0]&o[:,1]&~o[:,4]).sum()),"their misfit %.2f, the others' %.2f"%(np.median(q[o[:,0]&o[:,1]&~o[:,4]]),np.median(q[~(o[:,0]&o[:,1]&~o[:,4])])))
h={k:np.concatenate([a[k] for a in H]) for k in H[0]}; q=np.concatenate(Q); o=np.concatenate(O); good=o[:,0]&o[:,1]&~o[:,4]; i=np.flatnonzero(good); i=i[np.argsort(q[i])][:N]
print("chosen",len(i),"misfit",np.percentile(q[i],[5,50,95]).round(2).tolist(),"kept",dict(zip(M.B,o[i].sum(0).tolist())))
for k in ("hard","closer","strength","mu","kfr","soft","tors","srate","sleft","slong"): print("%-9s"%k,np.percentile(h[k][i],[5,50,95]).round(4).tolist())
np.savez(W+"msx_hands.npz",**{k:v[i] for k,v in h.items()})
