# where the wrists and the block are against the reference (mm, deg; reference axes), robot against the simulated runs with truth.npy
import numpy as np,glob,sys
exec(open('/DATA/dexgym/wristobs/tmp/zs.py').read().split("sim=[]")[0])
def ob(c): 
    T=len(c); r=oref[np.clip(np.arange(T)-9,0,704)]; return np.c_[1e3*(c[:,:3]-r[:,:3]),np.degrees((Rot.from_quat(c[:,3:])*Rot.from_quat(r[:,3:]).inv()).as_rotvec())]
def all_(w,o): x=np.c_[wr(w),ob(o)]; y=np.full((620,18),np.nan); y[:min(620,len(x))]=x[:620]; return y
B=[]
for r in 'GH':
    w=np.load(f'/DATA/dexgym/wristobs/tmp/rob/{R[r]}_wrist.npy')[:620].reshape(-1,14); o=np.load(f'/DATA/dexgym/wristobs/tmp/rep2/{r}_cube.npy'); n=min(len(w),len(o),620); ok=np.abs(w[:n]).sum(1)>0; n=int(ok.sum()); B.append(all_(w[:n],o[2:n+2] if len(o)>=n+2 else o[:n]))
D=[]
for g in sys.argv[1:]:
    for d in sorted(glob.glob(S+g+'/*')):
        try: t=np.load(d+'/truth.npy')
        except Exception: continue
        if len(t)>400: D.append(all_(t[:,40:54],t[:,54:61]))
D=np.array(D); print(len(D),'runs'); n=['Lx','Ly','Lz','Lrx','Lry','Lrz','Rx','Ry','Rz','Rrx','Rry','Rrz','bx','by','bz','brx','bry','brz']
for t in (300,340,350,360,370,375,380,385,390,395,400,405,410,415,420,430):
    lo,md,hi=np.nanpercentile(D[:,t],[5,50,95],0); s=np.nanstd(D[:,t],0)+.5; v=np.array([x[t] for x in B]); z=(v-md)/s; i=[j for j in range(18) if min(abs(z[:,j]))>1.6 and z[0,j]*z[1,j]>0]; print('%.2f'%(t/50),'; '.join('%s %.0f/%.0f sim %.0f [%.0f,%.0f]'%(n[j],v[0,j],v[1,j],md[j],lo[j],hi[j]) for j in i))
