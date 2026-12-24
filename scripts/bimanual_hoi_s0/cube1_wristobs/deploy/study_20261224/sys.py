# systematic part of the difference: mean over windows of the action from the robot's inputs minus the action from the simulation's inputs for the same motion, wrist components in units of the action, and which input group makes it
import numpy as np,glob
b=np.load('/DATA/dexgym/wristobs/code/artifacts/cube_new1/deploy/new1_s_39000_low.npz'); f4=np.float32; m,s=b['norm_mean'].astype(f4),b['norm_std'].astype(f4); W=[(b[f'w{i}'].astype(f4),b[f'b{i}'].astype(f4)) for i in range(4)]
def act(o):
    x=((o-m)/s).astype(f4)
    for i,(w,c) in enumerate(W):
        x=x@w.T+c
        if i<3: x=np.where(x>0,x,np.expm1(np.minimum(x,0)))
    return np.tanh(x)
G={}; p=0
for h in 'LR':
    for n,w in (('goals',380),('block seen',36),('finger angle',20),('finger speed',20),('wrist speed+down',9),('past actions',130)): G[h+' '+n]=slice(p,p+w); p+=w
T=[(350,375),(375,395),(395,410),(410,425),(425,450),(500,540),(540,575)]
for r,run in (('G','20261224T130614'),('H','20261224T130909')):
    ro=np.load(f'/DATA/dexgym/wristobs/tmp/rob/{run}_obs.npy')[:600].astype(f4); S=np.stack([x[:600,:1199] for x in (np.load(f) for f in sorted(glob.glob(f'/tmp/seen_s_*_{r}.npy'))) if len(x)>=625]).astype(f4); a=act(ro); B=np.stack([act(x) for x in S]); d=a-B.mean(0)
    print('==',run,'wrist part of the action: L move xyz, L turn xyz, R move xyz, R turn xyz  (order 40-52); robot minus simulation, mean over the window; [spread of single simulations]')
    for x,y in T:
        print('%.1f-%.1f s'%(x/50,y/50),d[x:y,40:].mean(0).round(2).tolist(),'[%.2f]'%B[:,x:y,40:].mean(1).std(0).mean(),'fingers mean abs %.2f [%.2f]'%(np.abs(d[x:y,:40].mean(0)).mean(),B[:,x:y,:40].mean(1).std(0).mean()))
        e=d[x:y,40:].mean(0); o=[]
        for g,sl in G.items():
            z=[]
            for v in S[:3]: q=ro[x:y].copy(); q[:,sl]=v[x:y,sl]; z.append(a[x:y]-act(q))
            z=np.mean(z,0).mean(0); o.append((float(np.abs(z[40:]).sum()),float(z[40:]@e/(e@e)),g))
        print('      share by group:','; '.join('%s %.0f %%'%(g,100*c) for _,c,g in sorted(o,reverse=True)[:6]))
