# how much the policy changes per 1000 iterations: mean |difference| of the action (units of the action, -1..1) on the inputs of the two robot runs, fingers and wrists, whole run and 6.4-9 s; and the angle between successive changes
import numpy as np
W='/DATA/dexgym/wristobs/'; f4=np.float32; O=np.concatenate([np.load(W+f'tmp/rob/{r}_obs.npy')[:570].astype(f4) for r in ('20261224T130614','20261224T130909')]); w=np.r_[320:450,890:1020]
def net(n):
    b=np.load(W+f'code/artifacts/cube_new1/deploy/{n}_low.npz'); m,s=b['norm_mean'].astype(f4),b['norm_std'].astype(f4); x=(O-m)/s
    for i in range(4):
        x=x@b[f'w{i}'].astype(f4).T+b[f'b{i}'].astype(f4)
        if i<3: x=np.where(x>0,x,np.expm1(np.minimum(x,0)))
    return np.tanh(x)
P=[('new1_m_26000','new1_m_27000'),('new1_m_27000','new1_m_28000'),('new1_n_29000','new1_n_30000'),('new1_r_31000','new1_r_32000'),('new1_s_33000','new1_s_34000'),('new1_s_36000','new1_s_37000'),('new1_s_38000','new1_s_39000'),('new1_s_39000','new1_u_40000'),('new1_s_39000','new1_v_40000'),('new1_u_40000','new1_u_41000'),('new1_v_40000','new1_v_41000'),('new1_s_39000','new1_v_41000'),('new1_s_39000','new1_u_43000'),('new1_m_28000','new1_s_39000')]
C={}; g=lambda n:C.setdefault(n,net(n))
for a,b in P:
    d=np.abs(g(b)-g(a)); print('%-14s -> %-14s fingers %.3f wrists %.3f | 6.4-9 s fingers %.3f wrists %.3f'%(a,b,d[:,:40].mean(),d[:,40:].mean(),d[w,:40].mean(),d[w,40:].mean()))
a=g('new1_v_40000')-g('new1_s_39000'); b=g('new1_v_41000')-g('new1_v_40000'); print('direction of two successive steps (1 same, 0 unrelated): %.2f'%((a*b).sum()/np.sqrt((a*a).sum()*(b*b).sum())))
