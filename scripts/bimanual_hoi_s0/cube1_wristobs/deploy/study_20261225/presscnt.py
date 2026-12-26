# presscnt.py POLICY...: fingers per hand that really press (within 3 mm of the block and the command at least 1 / 3 mm inside it), mean over the run, over 7-8.4 s and over 3.6-5 s; from press.py's files (robot: the 6 runs of fc_46000)
import numpy as np,sys
def row(tag,x,T):
    c=lambda b:((x[:,:,0]<=3)&(x[:,:,1]>=b)).reshape(len(x),len(T),2,5).sum(-1).astype(float); a,b=c(1),c(3); w=[(1,14),(7,8.4),(3.6,5)]
    print("%-18s n %2d pressing L/R:"%(tag,len(x)),"  ".join("%s-%s s %.2f/%.2f"%(*q,*a[:,(T>=q[0])&(T<q[1])].mean((0,1))) for q in w),"| by 3 mm %.2f/%.2f"%tuple(b.mean((0,1))))
z=np.load("press_fc_46000.npz"); row("ROBOT fc_46000",z["robot"],z["T"]/50)
for X in sys.argv[1:]: z=np.load(f"press_{X}.npz"); row("sim "+X,z["sim"],z["T"]/50)
