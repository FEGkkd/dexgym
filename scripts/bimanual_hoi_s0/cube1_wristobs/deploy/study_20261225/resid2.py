import numpy as np
W="/DATA/dexgym/wristobs/"; F=W+"tmp/flip/runs/"; z=np.load(W+"code/artifacts/cube_new1/deploy/new1_v_42000_low.npz",allow_pickle=True); q=z["q_ref"]; n=[a+b for a in "LR" for b in ("thumb","index","middle","ring","little")]; jn=("base bend","sideways","mid bend","tip bend")
C=np.stack([np.load(F+r+"/cmd.npy")[:700,14:54] for r in "20261225T131022 20261225T131221 20261225T131343 20261225T131457 20261225T131628 20261225T131755".split()]); d=np.degrees(C-q[:700])
for a,b in ((360,420),(180,250),(50,700)):
    print("%.1f-%.1f s: joints at their limit > 25 %% of the time (toward closing + / opening -)"%(a/50,b/50)); x=d[:,a:b]
    for j in range(40):
        up,dn=(x[...,j]>12.9).mean(),(x[...,j]<-12.9).mean()
        if max(up,dn)>.25: print("   %-8s %-9s +%2.0f %% -%2.0f %%  reference angle %.0f, command %.0f"%(n[j//4],jn[j%4],100*up,100*dn,np.degrees(q[a:b,j]).mean(),np.degrees(C[:,a:b,j]).mean()))
bend=[j for j in range(40) if j%4!=1]; print("all bending joints, whole run: share at closing limit %.1f %%, at opening limit %.1f %%"%(100*(d[:,50:,bend]>12.9).mean(),100*(d[:,50:,bend]<-12.9).mean()))
