import torch,glob,numpy as np
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_observation import V1GActor,V1GCritic
W='/DATA/dexgym/wristobs/'; torch.set_num_threads(4)
O=torch.tensor(np.concatenate([np.load(r) for r in sorted(glob.glob(W+'tmp/flip/runs/20261225T13*/obs.npy'))]).astype(np.float32)[::8])
O=O[O[:,380:389].abs().max(1).values>.5]; print(len(O),'used records')
R=W+'code/artifacts/cube_new1/runs/'
P=torch.load(R+'new1_p256/checkpoint_38000.pt',map_location='cpu',weights_only=False,mmap=True)['engine']['modules']['actor']['object_points.points']
c=torch.load(R+'new1_k10/checkpoint_33000.pt',map_location='cpu',weights_only=False,mmap=True)['engine']['modules']
for n,m in (('actor',V1GActor()),('critic',V1GCritic())):
    p=m.object_points; p.points.copy_(P); p.spread_evenly(c[n]['norm.mean'],c[n]['norm.var'].sqrt())
    with torch.no_grad():
        f=(p.features(O)-p.middle)*p.scale; print(n,'spread on robot records: min %.2f median %.2f max %.2f | middle, largest %.2f | scale %.0f..%.0f'%(f.std(0).min(),f.std(0).median(),f.std(0).max(),f.mean(0).abs().max(),p.scale.min(),p.scale.max()))
        x=(O-c[n]['norm.mean'])/c[n]['norm.var'].sqrt().clamp_min(1e-6); first=x@c[n]['net.0.weight'].T
        torch.manual_seed(0); g=f@(torch.randn(64,first.shape[1])*(.008 if n=='actor' else .1)); print('   with weights of the size reached last time, points against the rest at the first layer: %.3f'%(g.std(0).mean()/first.std(0).mean()))
torch.set_printoptions(precision=3,sci_mode=False,linewidth=200)
n=c['actor']
for h,at in enumerate((380,975)):
    s=slice(at,at+9); print(h,'norm mean',n['norm.mean'][s]); print('  norm std ',n['norm.var'][s].sqrt()); print('  robot mean',O[:,s].mean(0)); print('  robot std ',O[:,s].std(0)); print('  min',O[:,s].min(0).values,'\n  max',O[:,s].max(0).values)
