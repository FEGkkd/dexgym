"""Frozen L4 R3 paired evaluation. No optimizer, replay updates or checkpoint writes."""
import argparse, hashlib, json, os, time
from collections import Counter
from pathlib import Path
R3_SHA='641d876b479396939d8f6cc70d43c6414572ad4a329473866465ebef2e066b06'
PROFILES=('normal','busy','load')
E3=('nominal','offset_hard','kick_angular_hard')
MODES=('live','freeze_cur','freeze_tgt','freeze_tgt_pos')
REP=('nominal','multi_start','stress')

def log(*v): print(time.strftime('%F %T'),*v,flush=True)
def enc(v):
    def cast(x):
        return x.tolist() if hasattr(x,'tolist') else x.item()
    return json.dumps(v,default=cast,sort_keys=True,separators=(',',':'),allow_nan=False)
def write(p,v):
    s=enc(v)
    if p.exists():
        if p.read_text()!=s:raise FileExistsError(p)
        return
    tmp=p.with_suffix('.tmp')
    tmp.write_text(s)
    tmp.replace(p)
def read(p):return json.loads(p.read_text())

def lock(out):
    import jobs as J
    from l4_common import attach,validate_files,camera_fingerprint,sha,GT_SHA,R8_SHA
    sc=validate_files()
    ck=Path(os.environ['CK'])
    config=read(ck.parent.parent/'config.json')
    assert sha(ck)==R3_SHA and config['camera']==camera_fingerprint()
    assert config['teacher_sha256']==GT_SHA and config['friction']==.22
    base=J.e2_jobs()
    for i,j in enumerate(base):
        assert i==j['index']
        j.update(case_index=i,mode='live',seed=int(j.get('seed',20261217)),rep=0)
        d=list(j.get('domain') or [1.]*4)
        j['domain_original']=d.copy()
        d[0]=1.
        j['domain']=d
    groups=Counter(j['group'] for j in base)
    log('groups',groups)
    assert len(base)==185 and sum(groups[k] for k in E3)==23 and sum(groups[k] for k in REP)==75
    plan=dict(profiles=PROFILES,primary='case_index % 3, normal busy load',repeats=REP,
              r3_sha256=R3_SHA,teacher_sha256=GT_SHA,s1d_sha256=R8_SHA,friction=.22,
              camera=config['camera'],seed='1000 + case_index*10000 + rep; physics fixed',
              e3_modes=MODES,groups=groups,base=base)
    for p in (*PROFILES,'teacher'):
        items={}
        for r in (0,1,2):
            for j in base:
                if r and j['group'] not in REP:continue
                i=j['case_index']
                t=dict(j,rep=r,id=j['id']+1000*r,profile=p,beta=1. if p=='teacher' else 0.)
                if p!='teacher':
                    t=attach(t,p,1000+i*10000+r)
                items.setdefault('E2' if not r else 'REPEAT',[]).append(t)
        assert len(items['E2'])==185 and len(items['REPEAT'])==150
        if p!='teacher':
            items['E3']=[dict(j,mode=m,id=(j['id'] if k==0 else 7000000+k*1000+j['case_index']))
                for k,m in enumerate(MODES) for j in items['E2'] if j['group'] in E3]
        write(out/f'jobs_{p}.json',items)
    plan['jobs_sha256']={p:sha(out/f'jobs_{p}.json') for p in (*PROFILES,'teacher')}
    write(out/'protocol.json',plan)
    log('LOCKED',sha(out/'protocol.json'))

def run(out,p,W,K):
    import torch,numpy as np
    from l4_common import sha,validate_files, camera_fingerprint
    from l4_cpu import Pool,StudentRunner
    import pool as pp
    from r0_nominal import load_frozen
    torch.set_num_threads(1)
    torch.manual_seed(1000)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cudnn.benchmark=False
    np.random.seed(1000)
    validate_files()
    protocol=read(out/'protocol.json')
    path=out/f'jobs_{p}.json'
    assert sha(path)==protocol['jobs_sha256'][p] and camera_fingerprint()==protocol['camera']
    jobs=read(path)
    if p!='teacher':
        assert sha(Path(os.environ['CK']))==R3_SHA
        student,ck=load_frozen(os.environ['CK'])
        assert ck['label']=='L4@R3' and all(not v.requires_grad for v in student.parameters())
        orig={k:v.detach().clone() for k,v in student.state_dict().items()}
    probe=pp.Slot()
    pp._reset(probe,jobs['E2'][0])
    mu=float(probe.env.domain.factors[0,0])*.7
    assert abs(mu-.22)<1e-6
    del probe
    log('BEGIN',p,W,K,'mu',mu)
    pool=Pool(W,K)
    try:
        for key in ('E2','E3','REPEAT'):
            if key not in jobs:continue
            target=out/f'{key}_{p}.json'
            if target.exists():
                assert read(target)['jobs']==jobs[key]
                log('using completed',target);continue
            live=[]
            if key=='E3':
                have=read(out/f'E2_{p}.json')
                base={j['id']:j for j in have['jobs']}
                rows={s['id']:s for s in have['cases']}
                for j in jobs[key]:
                    if j['mode']=='live':
                        assert j==base[j['id']]
                        live.append(rows[j['id']])
            todo=[j for j in jobs[key] if key!='E3' or j['mode']!='live']
            assert all(j['domain'][0]==1 and not j['truncate'] and not j['record'] for j in todo)
            policy=None
            if p!='teacher':
                runner=StudentRunner(student.eval(),pool.W*pool.K,jobs=todo)
                policy=lambda items:runner(items,pool.K)
            log('starting',key,p,len(todo))
            result,fr,sec=pool.run(todo,policy,log=log,every=60.)
            if p!='teacher':
                if not all(torch.equal(v,orig[k]) for k,v in student.state_dict().items()):raise ValueError('weight change')
                assert runner.warmups==0
                del policy,runner
            by={c['id']:c for c in (result+live)}
            assert len(by)==len(jobs[key])==len(result)+len(live)
            data=[]
            for j in jobs[key]:
                c=by[j['id']]
                assert c['group']==j['group'] and c['mode']==j['mode'] and c['beta']==j['beta']
                assert c['teacher_frac']==(j['beta'] if c['steps'] else None)
                assert len(c['trace']['in_band'])==c['steps'] and abs(c['effective_mu']-.22)<1e-6
                plan=944+j.get('hold',0)-j['frame']
                assert 0<=c['ok']<=c['steps']<=plan and (not c['complete'] or c['steps']==plan)
                if p!='teacher':assert j['camera']['steps']==plan
                data.append(c)
            write(target,dict(jobs=jobs[key],cases=data,profile=p,workers=W,K=K,
                protocol_sha=sha(out/'protocol.json'),new_frames=fr,seconds=sec,reused_live=len(live)))
            log('DONE',key,p,len(data),round(sec,1),[(m,sum(c['complete'] for c in data if c['mode']==m),
                sum(c['ok'] for c in data if c['mode']==m)) for m in sorted(set(c['mode'] for c in data))])
    finally:pool.close()

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('profiles',nargs='+',choices=['plan','teacher',*PROFILES])
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--K',type=int,default=8)
    args=parser.parse_args()
    root=Path(os.environ['A'])/'raw'
    for p in args.profiles:
        if p=='plan':lock(root)
        else:run(root,p,args.workers,args.K)
