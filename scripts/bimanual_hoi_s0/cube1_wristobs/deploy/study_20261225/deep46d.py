# where the hands sit relative to the block ends at 7.4-8.4 s, and the same end heights for the runs of v42000 and the joined policy
import sys,json,glob,numpy as np; from pathlib import Path
src=open('deep46c.py').read(); exec(src[:src.index('with Pool')]); 
import inspect; run=Path(W+"flip/runs/20261225T131628"); w=np.load(run/"wrist.npy"); print("wrist.npy",w.shape,w[5].round(3).tolist()); print([k for k in b.d.keys() if "wrist" in k or "finger" in k or "tip" in k][:12]); print("reference block centre at 8.0 s",RF[400,:3,3].round(3).tolist(),"end A",(RF[400]@H[0])[:3].round(3).tolist(),"end B",(RF[400]@H[1])[:3].round(3).tolist())
OLD="20261224T201827 20261224T201943 20261224T202123 20261224T202256 20261224T202530 20261224T202755".split()
with Pool(6) as p: o=[x[0] for x in p.map(robot,OLD)]; RO=np.stack(p.map(ends,o)); RE=np.stack(p.map(ends,list(E)))
for nme,X in (("46000",RE),("42000",RO)): print(nme,"highest end A 7.7-8.9 s",X[:,385:445,0,2].max(1).round(0).astype(int).tolist(),"lowest end B 7.6-9",X[:,380:450,1,2].min(1).round(0).astype(int).tolist())
print("sim end A highest 7.7-8.9: median, 95 %, max",np.percentile(np.stack([ends(x)[385:445,0,2].max() for x in SE]),[50,95,100]).round(0).tolist())
