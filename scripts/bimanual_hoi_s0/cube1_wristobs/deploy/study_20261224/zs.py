# robot against the simulated runs flying themselves (39000 as installed, friction x1 and x2, 3 mm skin): which commands, angles and errors leave the simulated range first, before the block goes wrong at 8.0 s
import numpy as np,glob,sys
F5=('thumb','index','middle','ring','little'); N=[f'{h} {f}{k}' for h in 'LR' for f in F5 for k in range(4)]; A=['L x','L y','L z','L rx','L ry','L rz','R x','R y','R z','R rx','R ry','R rz']
from scipy.spatial.transform import Rotation as Rot
R={'G':'20261224T130614','H':'20261224T130909'}; S='/DATA/dexgym/wristobs/code/artifacts/cube_new1/sim2sim/'
def wr(w):  # (T,14) wrists -> relative to the reference: mm in reference axes and rotation vector in deg
    T=len(w); r=ref[np.clip(np.arange(T)-9,0,704)]; o=[]
    for h in (0,7): o+= [1e3*(w[:,h:h+3]-r[:,h//7,:3]),np.degrees((Rot.from_quat(w[:,h+3:h+7])*Rot.from_quat(r[:,h//7,3:]).inv()).as_rotvec())]
    return np.concatenate(o,1)
b=np.load('/DATA/dexgym/wristobs/code/artifacts/cube_new1/deploy/new1_s_39000_low.npz'); ref=b['wrist_ref']; oref=b['object_ref']
rob={}
for r in 'GH':
    c=np.load(f'/DATA/dexgym/wristobs/tmp/rep2/{r}.npy')[:620]; ro=np.load(f'/DATA/dexgym/wristobs/tmp/rob/{R[r]}_obs.npy')[:620]; q=np.degrees(np.c_[ro[:,416:436],ro[:,1011:1031]]); q=q-np.array([-3.8, 1.0, 0.3, 1.2, 0.8, 0.2, -1.4, -0.0, -1.5, -0.2, -0.8, -0.2, -0.4, -1.6, 0.0, -0.4, 0.8, -2.2, -0.2, -0.0, -0.7, -0.4, -1.4, 1.3, -0.1, -1.4, 0.4, -0.2, -0.0, 0.3, 0.7, -0.3, -0.7, -0.4, -0.3, -0.2, -0.1, 0.5, 0.0, 0.0]); rob[r]=dict(cw=wr(c[:,:14]),cf=np.degrees(c[:,14:54]),q=q)
sim=[]
for g in sys.argv[1].split(','):
    for d in sorted(glob.glob(S+g+'/*')):
        try: h=np.load(d+'/hands.npz')['hands']; a=np.load(d+'/arms.npy')
        except Exception: continue
        if len(h)<450: continue
        x=np.full((620,80),np.nan); x[:min(620,len(h))]=np.degrees(h[:620]); sim.append(dict(cf=x[:,:40],q=x[:,40:]))
print(len(sim),'simulated runs'); CF=np.array([s['cf'] for s in sim]); Q=np.array([s['q'] for s in sim])
T=[(50,150),(150,250),(250,300),(300,325),(325,350),(350,365),(365,375),(375,385),(385,395),(395,405),(405,415),(415,425)]
for name,X,key in (('command',CF,'cf'),('angle',Q,'q'),('error command-angle',CF-Q,'e')):
    print('==',name,'robot outside the simulated 2-98 % range by more than 1 deg in both runs: robot G/H, sim median [2,98]')
    for x,y in T:
        m=np.nanmean(X[:,x:y],1); lo,md,hi=np.nanpercentile(m,[2,50,98],0); v=[(rob[r]['cf']-rob[r]['q'] if key=='e' else rob[r][key])[x:y].mean(0) for r in 'GH']; o=[]
        for j in range(40):
            d=max(lo[j]-max(v[0][j],v[1][j]),min(v[0][j],v[1][j])-hi[j])
            if d>.6: o.append((d,'%s %.0f/%.0f sim %.0f[%.0f,%.0f]'%(N[j],v[0][j],v[1][j],md[j],lo[j],hi[j])))
        print('  %.1f-%.1f s:'%(x/50,y/50),'; '.join(t for _,t in sorted(o,reverse=True)[:7]))
