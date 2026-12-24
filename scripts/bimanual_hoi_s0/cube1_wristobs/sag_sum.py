import numpy as np,glob,os,sys; from scipy.spatial.transform import Rotation as Rot
W='/DATA/dexgym/wristobs/'; o=np.load(W+'code/artifacts/cube_new1/deploy/new1_s_39000_low.npz')['object_ref']; w=np.load(W+'code/artifacts/cube_new1/deploy/new1_s_39000_low.npz')['wrist_ref']; idx=np.clip(np.arange(714)-9,0,len(o)-1)
def ends(c,i): r=o[idx[i]]; A=Rot.from_quat(r[3:7]).as_matrix()[:,2]; s=np.sign((w[idx[i],0,:3]-w[idx[i],1,:3])@A); L=Rot.from_quat(c[i,3:7]).as_matrix()[:,2]; return [1e3*((c[i,:3]+k*s*.05*L)-(r[:3]+k*s*.05*A))[2] for k in (1,-1)]
for r in 'GH': c=np.load(W+f'tmp/rep2/{r}_cube.npy'); print('robot',r,'left / right end up, mm: 8.2 s %.0f/%.0f 8.4 s %.0f/%.0f 8.6 s %.0f/%.0f 9.4 s %.0f/%.0f'%tuple(x for i in (410,420,430,470) for x in ends(c,min(i,len(c)-1))))
for t in sys.argv[1:]:
    C=[np.load(f)['cube'] for f in sorted(glob.glob(W+f'code/artifacts/cube_new1/sim2sim/{t}/*/hands.npz'))]; k=[c for c in C if len(c)>430]
    if not k: print(t,'none got to 8.6 s of',len(C)); continue
    e=np.array([np.mean([ends(c,i) for i in (415,420,425)],0) for c in k]); l=np.array([ends(c,min(469,len(c)-1)) for c in k]); print(f'{t:16s} got to 8.6 s {len(k)}/{len(C)} | left end at 8.4 s median {np.median(e[:,0]):.0f}, lowest {np.sort(e[:,0])[:5].round(0).tolist()}, sunk over 12 mm: {(e[:,0]<-12).sum()} | right end 9.4 s median {np.median(l[:,1]):.0f}')
