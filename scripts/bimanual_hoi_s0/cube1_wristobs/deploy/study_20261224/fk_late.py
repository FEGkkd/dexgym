import numpy as np,glob
S='/DATA/dexgym/wristobs/code/artifacts/cube_new1/sim2sim/'
def ok(f): e=np.load(f)['err']; return len(e)>=714 and np.median(e[-5:,1])<=30 and e[-5:,0].max()<60,len(e)
for t in (420,470,520,570):
    v=[ok(f) for f in sorted(glob.glob(S+f'late_new1_s_39000/p{t}_*/hands.npz'))]; print('policy 39000 takes over on robot run H at %.1f s: success %d of %d, ends s'%(t/50,sum(a for a,_ in v),len(v)),[round(n/50,1) for _,n in v])
for c in ('new1_m_28000','avg_a_30000','new1_r_32000','new1_s_35000','new1_s_38000','new1_s_41000'):
    print(c,{x:'%d/%d'%(sum(ok(f)[0] for f in F),len(F)) for x in ('x1','x2','x3') for F in [glob.glob(S+f'conf_{c}_{x}_*/*/hands.npz')]})
n={}; 
for f in glob.glob(S+'*/*/truth.npy'): g=f.split('/')[-3]; n[g]=n.get(g,0)+1
print('groups with true states:',n); t=np.load(sorted(glob.glob(S+'e_new1_v_41000_x3_32/*/truth.npy'))[0]); print(t.shape,'goal column minus row at rows 0,100,300:',[t[i,61]-i for i in (0,100,300)])
