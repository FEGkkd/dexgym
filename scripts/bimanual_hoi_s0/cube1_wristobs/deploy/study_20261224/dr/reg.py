"""Which random factor decides over success?  Every robot of the graphics-card runs drew all factors of the training at once and independently, so the success of the quarter with the
smallest and the quarter with the largest value of one factor can be compared directly.  reg.py g_*_draws.npz... -> factors_quarters.csv"""
import numpy as np,glob,sys,csv
from math import erf,sqrt
D="/DATA/dexgym/wristobs/tmp/dr/"; F=[a for a in sys.argv[1:] if a[0]!="-"] or [f for f in sorted(glob.glob(D+"g_*_draws.npz")) if "_base@" in f]
Z=[np.load(f) for f in F]; c=lambda k:np.concatenate([z[k].reshape(len(z["good"]),-1) for z in Z]); good=c("good")[:,0].astype(float); n=len(good)
if "-shapes" in sys.argv or n<200: print({k:Z[0][k].shape for k in Z[0].files})
fr,st,jf,ze,fa,ed=c("friction"),c("strength"),c("jfriction"),c("zero"),c("factors"),c("edges"); nm=lambda x:np.linalg.norm(x,axis=1)
fr=fr*(1.0); L=[]
def add(name,x,unit): L.append((name,np.asarray(x,float).reshape(-1),unit))
h={"left":slice(0,5),"right":slice(5,10)}
if fr.shape[1]>=10:
    add("finger friction, mean of all fingers",fr[:,:10].mean(1),"mu"); add("finger friction, weakest of thumb/index/middle of both hands",fr[:,[0,1,2,5,6,7]].min(1),"mu")
    for s in h: add(f"finger friction {s} hand mean",fr[:,h[s]].mean(1),"mu"); 
    for i in range(10): add("finger friction "+("left " if i<5 else "right ")+["thumb","index","middle","ring","little"][i%5],fr[:,i],"mu")
add("finger strength, mean of all fingers",st[:,:10].mean(1),"x"); 
for i in range(10): add("finger strength "+("left " if i<5 else "right ")+["thumb","index","middle","ring","little"][i%5],st[:,i],"x")
add("joint friction, mean",jf.mean(1),"deg"); add("finger zero, rms of all fingers",np.sqrt((ze**2).mean(1)),"deg")
for i in range(min(10,ze.shape[1])): add("finger zero (signed) "+("left " if i<5 else "right ")+["thumb","index","middle","ring","little"][i%5],ze[:,i],"deg")
of=c("offset"); add("standing finger command offset, rms",np.sqrt(((of-.5)**2).mean(1)),"share of range"); add("encoder bias, rms",np.sqrt((c("encoder")**2).mean(1)),"deg")
for i in range(fa.shape[1]): add(f"domain factor {i} (0 friction, 1 mass, 2 stiffness, 3 damping)",fa[:,i],"x")
add("block short edge",ed[:,0],"mm" ); add("block long edge",ed[:,-1],"mm")
hm=c("hand_mm"); add("hand offset left",nm(hm[:,:3]),"mm"); add("hand offset right",nm(hm[:,3:6]),"mm"); add("hands relative to each other",nm(hm[:,:3]-hm[:,3:6]),"mm"); add("hands closer(-) or wider along y",hm[:,1]-hm[:,4],"mm")
hd=c("hand_deg"); add("hand turn left",nm(hd[:,:3]),"deg"); add("hand turn right",nm(hd[:,3:6]),"deg"); cm=c("cal_mm"); add("arm calibration error (visible)",nm(cm),"mm"); add("arm calibration turn",nm(c("cal_deg")),"deg")
add("pose bias",nm(c("pose_bias")),"mm"); add("pose turn bias",nm(c("rot_bias")),"deg"); add("pose delay",c("delay")[:,0],"controls")
add("finger commands late",c("f_late")[:,0],"controls"); add("wrist commands late",c("w_late")[:,0],"controls"); la=c("lag"); add("finger lag left",5+55*la[:,0],"ms"); add("finger lag right",5+55*la[:,-1],"ms")
ar=c("arm"); [add(f"arm {t}",.6+.8*ar[:,i],"x") for i,t in enumerate(("lag","speed cap","turn cap"))]
w=csv.writer(open(D+"factors_quarters.csv","w")); w.writerow("factor,unit,mean_lowest_quarter,mean_highest_quarter,success_lowest_pct,success_highest_pct,difference_points,p".split(",")); R=[]
for name,x,u in L:
    if x.std()<1e-9: continue
    q1,q3=np.quantile(x,.25),np.quantile(x,.75); a,b=x<=q1,x>=q3
    if a.mean()>.6 or b.mean()>.6: a,b=x<=x.min()+1e-9,x>=x.max()-1e-9
    pa,pb=good[a].mean(),good[b].mean(); p=good[a|b].mean(); se=sqrt(max(p*(1-p),1e-9)*(1/a.sum()+1/b.sum())); z=abs(pb-pa)/se; R.append((name,u,round(x[a].mean(),2),round(x[b].mean(),2),round(100*pa,1),round(100*pb,1),round(100*(pb-pa),1),round(1-erf(z/sqrt(2)),4)))
R.sort(key=lambda r:r[-1]); w.writerows(R); print(n,"robots, success",round(100*good.mean(),1),"%"); [print(*r,sep=" | ") for r in R]
