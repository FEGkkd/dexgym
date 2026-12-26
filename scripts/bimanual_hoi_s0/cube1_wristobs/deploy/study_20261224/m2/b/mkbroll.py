# makes broll.py from agent c's croll.py: more options per group, saves the draws, summary of the lag at 4.5 and 5.5 s
s=open('/DATA/dexgym/wristobs/tmp/m2/c/croll.py').read()
def r(a,b,n=1):
    global s
    assert s.count(a)>=1,a; s=s.replace(a,b)
r("D = '/DATA/dexgym/wristobs/tmp/m2/c/'","D = '/DATA/dexgym/wristobs/tmp/m2/b/'"); r("json.load(open('/DATA/dexgym/wristobs/tmp/m2/c/'+sys.argv[1]+'.json'))","json.load(open('/DATA/dexgym/wristobs/tmp/m2/b/'+sys.argv[1]+'.json'))")
# finger zero: more deg on some joints; true minus reading
r("Z = stack(lambda g: np.radians(z40*np.minimum(M['zero_sd_deg'], 1.)*opt(g, 'zsd', 1.)))","zad = lambda g: np.array([float(opt(g,'zadd',{}).get(str(i),0)) for i in range(40)]); Z = stack(lambda g: np.radians(z40*np.minimum(M['zero_sd_deg'], 1.)*opt(g, 'zsd', 1.)+zad(g)))")
# place: fixed offset of the block (mm and deg, own axes) after the random one
r("OBJ0 = t(np.c_[pos, rot])","PL = np.concatenate([np.tile(np.array(opt(g,'place',[0]*6),float),(m,1)) for g in GR]); Rr = Rot.from_quat(rot); pos = pos+Rr.apply(PL[:,:3]/1000); rot = (Rr*Rot.from_rotvec(np.radians(PL[:,3:]))).as_quat(); OBJ0 = t(np.c_[pos, rot])")
# lags: arm s, fingers s; systematic picture error about the block's axes; wrist command offset in a window
r("env._perturbed_object_pose =","""print('arm lag', pcfg.arm_lag_s, 'finger lag', pcfg.finger_lag_s, flush=True); object.__setattr__(q.config, 'arm_lag_s', stack(lambda g: np.full((m,1), opt(g,'armlag',float(pcfg.arm_lag_s))))); 
object.__setattr__(q.config,'finger_lag_s',tuple(pcfg.finger_lag_s)); FL = stack(lambda g: np.tile(np.array(opt(g,'flag',list(pcfg.finger_lag_s)),float),(m,1))); sf0 = q.sent_finger
WC = [(gi,)+tuple(w) for gi,g in enumerate(GR) for w in opt(g,'wcmd',[])]; now_k = [0]; sw0 = q.sent_wrist
def sent_wrist(state, wp, iw, **k):
    if WC:
        iw = iw.clone()
        for gi,a,z,o in WC:
            u = min(1., max(0., (now_k[0]-a)/10., 0.))*min(1., max(0., (z-now_k[0])/10.)); iw[gi*m:gi*m+m,:,:3] += u*t(np.array(o)*np.array([-1,-1,1.])/1000)
    return sw0(state, wp, iw, **k)
q.sent_wrist = sent_wrist
RB = stack(lambda g: np.tile(np.radians(np.array(opt(g,'rotbias',[0,0,0]),float)),(m,1)))
env._perturbed_object_pose =""")
r("d['wrist_position_bias'] = WB; return d","d['wrist_position_bias'] = WB; d['rotation_bias'] = d['rotation_bias']+RB; return d")
r("for k in range(UN):\n","for k in range(UN):\n    now_k[0] = k\n")
r("np.savez_compressed(D+tag+'.npz', rec=rec","np.savez_compressed(D+tag+'.npz', FR=FR.cpu().numpy()*.7, ST=ST.cpu().numpy(), Z=np.degrees(Z.cpu().numpy()), WB=1000*WB.cpu().numpy(), start=np.c_[1000*(Rot.from_quat(o0[3:]).inv().apply(pos-o0[:3])), (Rot.from_quat(o0[3:]).inv()*Rot.from_quat(rot)).as_rotvec(degrees=True)], rec=rec")
r("print('flight'","""for gi, g in enumerate(GR):
    s = slice(gi*m, gi*m+m); z = rec[s,:,2]; al = rec[s,:,-1]>0; T_ = [t_ for t_ in (45,50,55,58,62) if t_ < rec.shape[1]]; print('%-34s behind >20 deg at 4.5 s %3d, >35 at 5.5 s %3d, >35 at 5.8 %3d | lost by then %d of %d | median z %s' % (g['name'], (al[:,45]&(z[:,45]<-20)).sum(), (al[:,55]&(z[:,55]<-35)).sum() if rec.shape[1]>55 else -1, (al[:,58]&(z[:,58]<-35)).sum() if rec.shape[1]>58 else -1, (~al[:,min(55,rec.shape[1]-1)]).sum(), m, ' '.join('%.0f'%np.median(z[al[:,t_],t_]) for t_ in T_)), flush=True)
print('flight'""")
open('/DATA/dexgym/wristobs/tmp/m2/b/broll.py','w').write(s)
c=open('/DATA/dexgym/wristobs/tmp/m2/c/croll.sh').read().replace('m2/c/','m2/b/').replace('croll.py','broll.py').replace('CARD:-0','CARD:-1'); open('/DATA/dexgym/wristobs/tmp/m2/b/broll.sh','w').write(c)
import json
s39=[[0,'s_39000']]
json.dump(dict(m=256,seed=1,until=300,groups=[dict(name='base',nets=s39),dict(name='mu .2-.3',nets=s39,mu=[.2,.3]),dict(name='mu .3-.3',nets=s39,mu=[.3,.3]),dict(name='mu .5-.5',nets=s39,mu=[.5,.5]),dict(name='no contact offset',nets=s39,add=0),dict(name='start at reference',nets=s39,start=[0,0,0,0])]),open('/DATA/dexgym/wristobs/tmp/m2/b/g1.json','w'))
