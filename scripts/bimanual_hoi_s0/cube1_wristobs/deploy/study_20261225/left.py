# is the LEFT hand holding the block down while the right end lifts (7.0-8.4 s)?  distance of each left finger to the block, where it touches (block frame: -x top, +x bottom, +z right end), and how hard it pushes: command minus reading (deg) of the bending joints x stiffness = torque share; robot runs 1-6 (5, 6 lift) against the simulation
import numpy as np,glob,os,json
W="/DATA/dexgym/wristobs/"; F=W+"tmp/flip/runs/"; R="20261225T131022 20261225T131221 20261225T131343 20261225T131457 20261225T131628 20261225T131755".split()
g=np.load("gap46.npz",allow_pickle=True); a,ap,T=g["a"],g["ap"],list(g["T"]); s=np.load("trueg_fc_46000.npz"); print("trueg keeps all ten fingers:",s["g"].shape); Ts=list(s["T"])
n="thumb index middle ring little".split(); top=lambda q:("top" if q[0]<-23 else "bottom" if q[0]>23 else "near" if q[1]<-23 else "far" if q[1]>23 else "end" if abs(q[2])>48 else "?")
for f in range(5):
    print("LEFT",n[f],"mm | face,z")
    for k in range(355,426,10):
        i,j=T.index(k),Ts.index(k); fs=[top(p) for p in s["p"][:,j,f]]; m=max(set(fs),key=fs.count)
        print("  %.1f"%(k/50),["%d %s %d"%(a[r,i,f],top(ap[r,i,f]),ap[r,i,f,2]) for r in range(6)],"| sim %.0f (%.0f..%.0f) %s z %.0f"%(*np.percentile(s["g"][:,j,f],(50,5,95)),m,np.median(s["p"][:,j,f,2])))
cm=[np.load(F+r+"/cmd.npy")[:700,14:34] for r in R]; jo=[np.load(F+r+"/joints.npy")[:700,14:34] for r in R]
ss=[]
for f in sorted(glob.glob(W+"code/artifacts/cube_new1/sim2sim/my_mj?_*/fc_46000__*/hands.npz"))[::4]:
    h=np.load(f)["hands"]; ss.append((h[:700,:20],h[:700,40:60]))
print("LEFT load = command - reading, deg, mean of joints 1,3,4 of each finger, averaged over 0.2 s; + = pushes to close")
for k in range(355,426,10):
    L=lambda c,q:np.degrees((c-q)[k-5:k+5]).mean(0).reshape(5,4)[:,[0,2,3]].mean(1)
    print("  %.1f"%(k/50),[L(c,q).round(1).tolist() for c,q in zip(cm,jo)],"| sim",np.median([L(c,q) for c,q in ss],0).round(1).tolist())
