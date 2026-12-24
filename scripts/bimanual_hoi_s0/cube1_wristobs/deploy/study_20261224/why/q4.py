# question 4 and 6: table of factors for all robot runs
from lib import *
def blk(o):   # block pose used by the policy at each control in the reference frame: seen newest = block in left wrist
    w=o['wrist'][:,0]; s=o['seen'][:,0,0]; ok=(np.abs(w[:,3:]).sum(1)>0)&(np.abs(s[:,3:]).sum(1)>0); w=np.where(ok[:,None],w,[0,0,0,0,0,0,1]); s=np.where(ok[:,None],s,[0,0,0,0,0,0,1]); q=R.from_quat(w[:,3:]); return np.c_[w[:,:3]+q.apply(s[:,:3]),(q*R.from_quat(s[:,3:])).as_quat()],ok
def err(c,late=2):
    n=len(c); g=np.minimum(np.maximum(np.arange(n)-9-late,0),704); r=(R.from_quat(oref[g,3:7]).inv()*R.from_quat(c[:,3:])).as_rotvec(degrees=True); return 1e3*np.linalg.norm(c[:,:3]-oref[g,:3],axis=1),r
if __name__=='__main__':
    print('run | policy | n | block start against reference mm, rotvec deg | wrist start mm L R | finger start rms deg | pose age median / 95 / max before 6 s | held controls | control step ms max | err deg at 2 2.5 3 3.5 4 4.5 5 5.5 6 7 8 9 10 12 14')
    for d in sorted(RUNS.iterdir()):
        if not d.is_dir() or d.name.endswith('161024'): continue
        r=d.name.split('T')[1]; day=d.name[4:8]
        try: o=rec(d.name)
        except Exception as e: print(r,'?',e); continue
        c,ok=blk(o); mm,rv=err(c); n=len(c); e=np.linalg.norm(rv,axis=1); w=o['wrist'][5:10]; q=o['joints'][5:10,14:]; a=o['info'][:300,2]; st=np.diff(o['stamps'][:n,0])/1e6
        at=lambda t: '%3.0f'%e[int(t*50)] if n>t*50 and ok[int(t*50)] else '  -'
        print(day,r,'%s@%d'%(o['meta']['policy']['run'],o['meta']['policy']['iteration']),n,'| %.0f mm'%np.median(mm[3:10]),np.median(rv[3:10],0).round(0).astype(int),'| wrist',(1e3*np.linalg.norm(w[:,:,:3]-wref[0][None,:,:3],axis=2).mean(0)).round(1),'| fingers %.1f'%np.degrees(np.sqrt(((q-qref[0])**2).mean())),'| age %.0f %.0f %.0f'%(np.median(a),np.percentile(a,95),a.max()),'held %d'%o['info'][:300,3].sum(),'step %.0f'%st.max(),'|',' '.join(at(t) for t in (2,2.5,3,3.5,4,4.5,5,5.5,6,7,8,9,10,12,14)))
