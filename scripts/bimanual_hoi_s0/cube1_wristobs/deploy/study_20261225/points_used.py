# points_used.py: does the policy use the object points?  Recorded robot observations through the network as trained, with the
# points' numbers held at their mean over the run (no information left), with the block drawn longer/shorter, and against the
# difference between two checkpoints.  Finger action in degrees (1.0 = 14 deg), wrist in mm (1.0 = 25 mm).
import numpy as np,glob,sys
sys.path.insert(0,'/DATA/dexgym/wristobs/code/scripts/bimanual_hoi_s0/cube1_wristobs/deploy')
import json
W='/DATA/dexgym/wristobs/'
elu=lambda x:np.where(x>0,x,np.expm1(np.minimum(x,0)))
def load(n):
    z=np.load(W+'code/artifacts/cube_new1/deploy/new1_%s_low.npz'%n,allow_pickle=True); return {k:np.asarray(z[k],np.float32) for k in z.files if k[:2] in('w0','w1','w2','w3','b0','b1','b2','b3','p_') or k.startswith('norm')}
COL=(380,975)
def feat(p,O,stretch=1.):
    P=p['p_points']*np.float32([1,1,1]); ax=np.argmax(np.ptp(P,0)); P=P.copy(); P[:,ax]*=stretch; out=[]
    for h,at in enumerate(COL):
        s=O[:,at:at+9]; x,y=s[:,3:6],s[:,6:9]; R=np.stack((x,y,np.cross(x,y)),1)
        q=(s[:,None,:3]+np.einsum('pk,tkj->tpj',P,R))/.05
        v=elu(elu(q@p['p_w0'].T+p['p_b0'])@p['p_w1'].T).max(1) if False else elu((elu(q@p['p_w0'].T+p['p_b0'])@p['p_w1'].T).max(1)+p['p_b1'])
        m=np.tile(np.float32([h==0,h==1]),(len(O),1)); out.append(elu(np.concatenate((v,m),1)@p['p_w2'].T+p['p_b2']))
    f=np.concatenate(out,1); return (f-p['p_middle'])*p['p_scale'] if 'p_middle' in p else f
def act(p,O,f=None):
    a=((O-p['norm_mean'])/p['norm_std'])@p['w0'].T+p['b0']; g=0 if f is None else f@p['p_enter'].T
    x=elu(a+g)
    for k in(1,2): x=elu(x@p['w%d'%k].T+p['b%d'%k])
    return np.tanh(x@p['w3'].T+p['b3']),a,g
R=sorted(glob.glob(W+'tmp/flip/runs/20261225T13*')); O=np.concatenate([np.load(r+'/obs.npy') for r in R if np.load(r+'/obs.npy').shape[1]==1199]).astype(np.float32)
O=O[np.isfinite(O).all(1)&(np.abs(O[:,380:389]).max(1)>.5)][::4]; print(len(R),'robot runs',O.shape,'last recorded action',np.abs(np.load(R[0]+'/action.npy')).mean().round(2))
base=load('k10_33000'); A0=act(base,O)[0]
d=lambda A,B:'fingers mean %.2f deg, p95 %.2f | wrist mean %.2f mm'%(14*np.abs(A-B)[:,:40].mean(),14*np.percentile(np.abs(A-B)[:,:40],95),25*np.abs(A-B)[:,40:43].mean())
for n in sys.argv[1:] or('p256_34000','p256_36000','p256_38000','p256a_38000'):
    p=load(n); f=feat(p,O); A,a,g=act(p,O,f); print(n)
    print('  size of the points part against the rest at the first layer: %.3f'%(np.std(g,0).mean()/np.std(a,0).mean()))
    print('  points held at their mean     ',d(A,act(p,O,np.tile(f.mean(0),(len(O),1)))[0]))
    print('  points removed (0)            ',d(A,act(p,O,f*0)[0]))
    for s in(.7,1.3): print('  block drawn %.1f times as long '%s,d(A,act(p,O,feat(p,O,s))[0]))
    print('  whole change since 33000      ',d(A,A0))
a,b=load('p0_38000'),load('p0_37000'); print('p0: change since 33000            ',d(act(a,O)[0],A0)); print('p0: 37000 to 38000                ',d(act(a,O)[0],act(b,O)[0]))
