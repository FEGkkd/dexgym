# finger_zero with and without DEXGYM_HAND_REACH: old values unchanged without it; with it only middle, ring and little of a hand move, together
import sys,torch,numpy as np; from dataclasses import replace
import dexgym.tasks.direct.bimanual_hoi_s0.perception as P
p=P.Perception(); assert p.config.hand_reach_deg==(-5.,1.),p.config.hand_reach_deg; q=P.Perception(replace(p.config,hand_reach_deg=None)); n=4096; s=torch.zeros((n,P.PERCEPTION_WIDTH)); s[:,P._SEED]=torch.arange(n).float()+5; s[:,P._ARM_SCALE]=1; s[:,P._SCALE]=1
for x in (p,q): x.set_gap(10**6,'cpu')
a,b=[np.degrees(x.finger_zero(s).numpy()).reshape(n,2,5,4) for x in (p,q)]; d=a-b
print('without: %.2f to %.2f'%(b.min(),b.max()),'| with: %.2f to %.2f'%(a.min(),a.max()),'| shift %.2f to %.2f, mean %.2f'%(d[:,:,2:].min(),d[:,:,2:].max(),d[:,:,2:,0].mean()))
ok=[abs(d[:,:,:2]).max()==0,abs(d[...,1]).max()==0,np.ptp(d[:,:,2:][...,[0,2,3]],axis=(2,3)).max()<1e-4,abs(np.corrcoef(d[:,0,2,0],d[:,1,2,0])[0,1])<.05,abs(np.corrcoef(d[:,1,2,0],b[:,1,2,0])[0,1])<.05,'hand_reach_deg' not in str(q.config.to_dict() if hasattr(q.config,'to_dict') else '')]; print('thumb+index unchanged, sideways 0, same for the three fingers, hands independent, independent of own zero, not recorded when off:',ok); sys.exit(not all(ok))
