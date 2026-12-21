"""Audit paired closed loops and export statistics, never load a simulator or weights."""
from pathlib import Path
import json, csv, hashlib, argparse
import numpy as np
from zipfile import ZipFile, ZIP_DEFLATED
from plot_sensor_zero import plot
ROOT=Path(__file__).resolve().parent
D=ROOT/'evals/zero_sensor'
N=944
LEVELS=['L1b','L2','L3','L4_normal','L4_busy','L4_load']
def read(p):
    return json.loads(p.read_text())
def hash256(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def rollup(d,ref,name):
    n=d['steps']
    assert d['complete']==(n==N and d['reason']=='end')
    assert d['frozen'] and d['device']=='CPU fp32' and d['level']==name
    assert not d['teacher_frac'] and not d['beta'] and abs(d['measured_factor_times_0p7']-.22)<1e-6
    assert d['group']=='nominal' and d['job']==ref['job'] and d['id']==9000000
    assert d['weight_sha']==ref['weight_sha']=='eabc9442072a67244603689e1c1e14cda6fad04b7fb7399c5250160fd3bd505a'
    assert d['job_sha']==ref['job_sha'] and d['initial']==ref['initial']
    assert d['job_sha']==hashlib.sha256(json.dumps(d['job'],sort_keys=True).encode()).hexdigest()
    assert d['trace']['cursor']==ref['trace']['cursor'][:n]
    t=d['trace'];p,r,c=(np.array(t[k]) for k in ('pos','rot','cursor'))
    ok=(p<=10)&(r<=15)
    assert int(((p<10)&(r<15)).sum())<=d['ok']<=int(ok.sum())
    b=np.array(d['nbox'])
    assert len(b)==len(p)==len(r)==n and min(d['available'])>=1024
    summary={k:d[k] for k in ('level','steps','reason','ok','complete','final_ok','end_frame','rot_rms','pos_rms','action_sha')}
    failed=np.where(~ok)[0]
    last_good=int(np.flatnonzero(ok)[-1]) if ok.any() else -1
    summary.update(seed=d.get('seed'),ok_pct=round(100*d['ok']/N,2),passed=bool(d['complete'] and d['final_ok']),
        pos_end=float(p[-1]),rot_end=float(r[-1]),peak_pos=float(p.max()),peak_rot=float(r.max()),
        box_min=int(b.min()),box_p50=float(np.median(b)),available_min=min(d['available']),
        last_bad_ref=int(c[failed[-1]]) if failed.size else None,
        terminal_bad_start=int(c[last_good+1]) if last_good<n-1 else None,
        terminal_bad_box_min=int(b[last_good+1:].min()) if last_good<n-1 else None)
    summary['windows']={}
    for lo,hi in ((0,119),(120,229),(230,270),(271,449),(450,540),(541,934)):
        z=(c>=lo)&(c<=hi)
        summary['windows'][f'{lo}-{hi}']=[int(ok[z].sum()),int(z.sum())]
    if name!='L1b':
        assert all(hash256(ROOT/k)==v for k,v in d['sources'].items())
        summary.update(missing_pct_p50=100*float(np.median(d['missing']))/1024,
                       missing_pct_p95=100*float(np.percentile(d['missing'],95))/1024)
    use=np.ones(n,dtype=bool)
    if name.startswith('L4'):
        times=np.arange(n)*20.
        f,repeat,cold,arr=[np.array(d[k]) for k in ('frames','repeat','cold','arrival_ms')]
        assert d['repeat_verified'] and not d['overrun'] and (arr<=times+1.e-6).all()
        assert (np.diff(f)>=0).all() and np.array_equal(repeat,np.r_[False,np.diff(f)==0])
        for field in ('nbox','available','missing','interior_holes','edge_holes'):
            assert not np.any(np.diff(d[field])[repeat[1:]])
        use=~repeat
        summary.update(start_ms=d['start_ms'],repeats=int(repeat.sum()),cold=int(cold.sum()),
                       updates=int(use.sum()),update_hz=float(50*use.sum()/n))
        for field in ('depth','rgb'):
            a=np.array(d['age_'+field+'_ms'])
            assert len(a)==n and np.all((times-a)<=arr+1e-6)
            summary[field+'_p50_ms'],summary[field+'_p95_ms']=map(float,np.percentile(a,[50,95]))
    if name=='L3' or name.startswith('L4'):
        for k in ('interior','edge'):
            total=np.array(d[k+'_pixels'])[use];holes=np.array(d[k+'_holes'])[use]
            assert (total>=holes).all() and total.sum()>0
            summary[k+'_holes_pct']=float(100*holes.sum()/total.sum())
    return summary
def run(final):
    ref=read(D/'L1b/nominal_0.json')
    assert ref==read(ROOT/'evals/zero_fixed/L1b/nominal_0.json')
    summary={};rows=[]
    for l in LEVELS:
        for path in sorted((D/l).glob('nominal_*.json')):
            i=int(path.stem.split('_')[-1])
            d=read(path)
            if l!='L1b':assert d['seed']==1000+i
            item=rollup(d,ref,l)
            if l!='L1b':
                baseline='L1b' if l=='L2' else 'L2' if l=='L3' else 'L3'
                j=0 if l=='L2' else i
                prev=summary.get(baseline,{}).get(str(j))
                if prev is not None:
                    item.update(baseline=baseline,delta_ok=item['ok']-prev['ok'],
                           delta_steps=item['steps']-prev['steps'],delta_pp=round(100*(item['ok']-prev['ok'])/N,2))
            summary.setdefault(l,{})[str(i)]=item
            rows.append({k:v for k,v in item.items() if k!='windows'})
            print(l,i,item['steps'],item['ok'],item['reason'],item.get('delta_ok'),item['terminal_bad_start'],item['end_frame'])
    if final:assert all('0' in summary.get(k,{}) for k in LEVELS)
    out=dict(sha=ref['weight_sha'],job_sha=ref['job_sha'],initial=ref['initial'],levels=summary)
    out['controls']={}
    for path in sorted((D/'diagnostics').glob('*_summary.json')):
        tag=path.name[:-len('_summary.json')]
        d=read(path.parent/(tag+'.json'))
        item=rollup(d,ref,d['level'])
        assert item==read(path) and d['control']==tag
        out['controls'][tag]=item
    (D/'sensor_summary.json').write_text(json.dumps(out,indent=2)+'\n')
    with (D/'sensor_cases.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader()
        w.writerows(rows)
    plot(D)
    if final:
        with ZipFile(D/'sensor_traces.zip','w',compression=ZIP_DEFLATED,compresslevel=2) as z:
            for p in sorted(D.glob('*/nominal_*.json')):z.write(p,str(p.relative_to(D)))
            for p in sorted((D/'diagnostics').glob('*.json')):z.write(p,str(p.relative_to(D)))
            for p in ('sensor_summary.json','sensor_cases.csv','sensor_overview.png'):
                z.write(D/p,p)
            for p in ['observer.py','projector.py','timing.py','zero_run.py','zero_sensor.py',
                      'summarize_sensor.py','diagnose_sensor.py','plot_sensor_zero.py','cpu.sh','run_cpu.py']:
                z.write(ROOT/p,'code/'+p)
        with ZipFile(D/'sensor_traces.zip') as z:assert z.testzip() is None
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--final',action='store_true')
    run(ap.parse_args().final)
