import numpy as np,glob,os
W="/DATA/dexgym/wristobs/"; F=W+"tmp/flip/runs/"; R="20261225T131022 20261225T131221 20261225T131343 20261225T131457 20261225T131628 20261225T131755".split()
D=np.degrees; rb=[(D(np.load(F+r+"/cmd.npy")[:700,14:54]),D(np.load(F+r+"/joints.npy")[:700,14:54])) for r in R]; ss=[]; tr=[]
for f in sorted(glob.glob(W+"code/artifacts/cube_new1/sim2sim/my_mj?_*/fc_46000__*/hands.npz"))[::4]:
    h=D(np.load(f)["hands"])[:700]; ss.append((h[:,:40],h[:,40:]))
def med(X,i,k): return np.median([x[i][k-3:k+4].mean(0) for x in X],0)
print("LEFT thumb joints 0-3 [command | reading], deg: robot median of six ; simulation median")
for k in (365,375,380,385,390,395,400,405): print("  %.1f"%(k/50),"robot",med(rb,0,k)[:4].round(1).tolist(),"|",med(rb,1,k)[:4].round(1).tolist(),"; sim",med(ss,0,k)[:4].round(1).tolist(),"|",med(ss,1,k)[:4].round(1).tolist())
n=[s+f for s in "LR" for f in ("thumb","index","middle","ring","little")]
L=lambda X:np.array([(c-q).reshape(-1,10,4)[:,:,[0,2,3]].mean(2) for c,q in X])   # run,time,finger
a,b=L(rb),L(ss); print("closing load (deg, mean of 3 bending joints), mean over windows, robot / sim per finger")
for lo,hi in ((60,120),(120,180),(180,240),(240,300),(300,360),(360,400),(400,460),(460,530),(530,600),(600,690)):
    x=np.clip(a[:,lo:hi],0,None).mean((0,1)); y=np.clip(b[:,lo:hi],0,None).mean((0,1)); print("%4.1f-%4.1f s"%(lo/50,hi/50)," ".join("%s %.1f/%.1f"%(n[f],x[f],y[f]) for f in range(10)))
