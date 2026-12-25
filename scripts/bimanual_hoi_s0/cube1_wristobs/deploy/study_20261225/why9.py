# why9.py NAME: exam runs lost at 8.6-10.6 s against those kept: hand settings, slips and block error just before (7.6-8.6 s)
import sys,glob,json,os,numpy as np; p=sys.argv[1]; B="/DATA/dexgym/wristobs/code/artifacts/cube_new1/sim2sim/"
src=open("/DATA/dexgym/wristobs/tmp/m2/phase46.py").read(); os.chdir("/DATA/dexgym/wristobs/tmp/m2"); exec(src[:src.index("def paths")])
rows=[]
for f in sorted(glob.glob(B+f"s5_{p}/*/hands.npz")):
    h=np.load(f); c=h["cube"]; n=len(c); g=os.path.basename(os.path.dirname(f)).split("_"+p)[0]
    if g=="short" or n<430: continue
    M=[C.mat(x) for x in c[:min(n,714)]]; s=min(sym,key=lambda s:C.angle((IR[0]@M[5]@s)[:3,:3])); D=np.stack([IR[max(0,k-9)]@M[k]@s for k in range(380,430)]); R=np.degrees(np.stack([np.array([D[k,2,1]-D[k,1,2],D[k,0,2]-D[k,2,0],D[k,1,0]-D[k,0,1]])/2 for k in range(50)])).mean(0); P=1e3*D[:,:3,3].mean(0)
    H=h["hands"][380:430]; L=np.degrees(np.abs(H[:,:40]-H[:,40:80])).reshape(50,10,4).sum(-1).mean(0)
    rows.append((g,n<714 and 430<=n<530,n>=714,*R,*P,*L))
lost=[r for r in rows if r[1]]; ok=[r for r in rows if r[2]]; print(p,"lost at 8.6-10.6:",len(lost),"kept:",len(ok)); N=["rot x","rot y","rot z","pos x","pos y","pos z"]+["load "+x for x in "Lth Lin Lmi Lri Lli Rth Rin Rmi Rri Rli".split()]
a=np.array([r[3:] for r in lost],float); b=np.array([r[3:] for r in ok],float)
for i,nm in enumerate(N): print("%-9s lost %6.1f [%5.1f %5.1f] | kept %6.1f [%5.1f %5.1f] | d %.1f"%(nm,np.median(a[:,i]),*np.percentile(a[:,i],[20,80]),np.median(b[:,i]),*np.percentile(b[:,i],[20,80]),(a[:,i].mean()-b[:,i].mean())/(b[:,i].std()+1e-6)))
