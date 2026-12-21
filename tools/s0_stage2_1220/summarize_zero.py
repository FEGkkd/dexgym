"""Verify paired rollouts, write summary and plots. Pure CPU. No simulation."""
import json,csv,statistics,hashlib
from pathlib import Path
from argparse import ArgumentParser

LEVELS=('L0','L1a','L1b')
FIRST=[0,1,2,7,8,15,16,20,21]
BASE=Path('evals/zero_fixed')
def read(path):
    return json.loads(path.read_text())
def calc(d):
    t=d['trace']
    assert d['steps']==len(t['pos'])==len(t['rot'])==len(t['cursor'])
    assert not d['teacher_frac'] and not d['beta']
    box=d.get('nbox',[256]*d['steps'])
    assert len(box)==d['steps']
    fail=[int(k) for k,p,r in zip(t['cursor'],t['pos'],t['rot']) if p>10 or r>15]
    z={k:d[k] for k in ('id','group','frame','steps','ok','complete','final_ok','reason','end_frame','pos_rms','rot_rms')}
    changes=[abs(a-b) for a,b in zip(box,box[1:])]
    first=len(box)
    while first>0 and (t['pos'][first-1]>10 or t['rot'][first-1]>15):
        first-=1
    z.update(max_delta_box=max(changes,default=0),delta_box_ge40=sum(v>=40 for v in changes),
             final_run_bad_from_frame_rounded=t['cursor'][first] if first<len(box) else None,
             min_box_final_run_bad_rounded=min(box[first:],default=None),
             box_min=min(box),box_median=statistics.median(box),box_max=max(box),
             pos_final=t['pos'][-1],rot_final=t['rot'][-1],last_bad_rounded=max(fail,default=None),
             peak_pos=max(t['pos']),peak_rot=max(t['rot']),
             source='checks/cpu_dev.json' if 'weight_sha' not in d else 'zero_run.py')
    return z
def fresh(p):
    d=read(p)
    assert d['frozen'] and d['weight_sha']==sha
    assert abs(d['measured_factor_times_0p7']-.22)<1e-6 and d['job']['domain'][0]==1.
    assert d['job']['id']==d['id'] and min(d['available'])>=1024
    assert hashlib.sha256(json.dumps(d['job'],sort_keys=True).encode()).hexdigest()==d['job_sha']
    return d
def run():
    previous=read(Path('checks/cpu_dev.json'))['cases']
    cases=read(Path('../s0_fixed_1219/dev_cases.json'))
    assert read(BASE/'L0/dev_00.json')['trace']==previous[0]['trace']
    summary={'sha':sha, 'indices':ids, 'baseline':'original CPU for unmodified cases 1-19 if not rerun, verified index 0 trace', 'levels':{}, 'comparisons':{}}
    rows=[]
    grouped={level:{} for level in LEVELS}
    for i in ids:
        pairs=[]
        for level in LEVELS:
            p=BASE/level/f'dev_{i:02}.json'
            if p.exists():
                d=fresh(p)
                j=d['job']
                assert d['level']==level
                assert all(j[k]==v for k,v in cases[i].items() if k!='domain')
                assert j['domain'][1:]==(cases[i].get('domain') or [1.]*4)[1:]
                pairs.append((d['initial'],d['job_sha']))
            else:
                assert level=='L0' and 1<=i<=19 and (cases[i].get('domain') or [1.])[0]==1.
                d=previous[i]
            assert d['group']==cases[i]['group'] and d['id']==9000000+i
            row=dict(level=level,index=i,**calc(d))
            rows.append(row);grouped[level][i]=row
        assert len(set(pairs))==1
    for level in LEVELS:
        r=list(grouped[level].values())
        a=[fresh(BASE/level/f'nominal_{i}.json') for i in range(3)]
        assert a[0]==read(BASE/level/'dev_00.json')
        assert len({d['initial'] for d in a})==len({d['job_sha'] for d in a})==1
        bounds=[(0,119),(120,229),(230,270),(271,449),(450,540),(541,934)]
        win={}
        t=a[0]['trace']
        for lo,hi in bounds:
            ii=[k for k,c in enumerate(t['cursor']) if lo<=c<=hi]
            win[f'{lo}-{hi}']=[sum(t['pos'][k]<=10 and t['rot'][k]<=15 for k in ii),len(ii)]
        summary['levels'][level]=dict(nominal=calc(a[0]),nominal_windows_rounded=win,
            nominal_pass=sum(int(d['steps']==944 and d['complete'] and d['final_ok']) for d in a),
            action_hashes=[d['action_sha'] for d in a],
            identical=len(set(d['action_sha'] for d in a))==1 and a[0]['trace']==a[1]['trace']==a[2]['trace'],
            available_min=min(min(fresh(p)['available']) for i in ids if (p:=BASE/level/f'dev_{i:02}.json').exists()),
            complete=sum(d['complete'] for d in r),finish_in_band=sum(d['complete'] and d['final_ok'] for d in r),
            total_ok=sum(d['ok'] for d in r),steps=sum(d['steps'] for d in r),
            failed=[d['index'] for d in r if not d['complete']])
    for a,b in [('L0','L1a'),('L1a','L1b'),('L0','L1b')]:
        x=grouped[a];y=grouped[b]
        summary['comparisons'][a+'->'+b]={'lost':[i for i in ids if x[i]['complete'] and not y[i]['complete']],
            'gained':[i for i in ids if not x[i]['complete'] and y[i]['complete']],
            'delta_ok':sum(y[i]['ok']-x[i]['ok'] for i in ids)}
    for level in ('mixed','front','mixed_extra','separate'):
        p=BASE/level/'nominal_0.json'
        if p.exists():
            d=fresh(p);ref=fresh(BASE/'L1b/nominal_0.json')
            assert d['initial']==ref['initial'] and d['job_sha']==ref['job_sha']
            summary.setdefault('diagnostics',{})[level]=calc(d)
    with (BASE/'pairs.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,rows[0].keys());w.writeheader();w.writerows(rows)
    (BASE/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    for l,r in summary['levels'].items():
        print(l, r['nominal_pass'],r['identical'],r['complete'],r['finish_in_band'],r['total_ok'],r['failed'])
    print(summary['comparisons'])
    from plot_zero import plot
    plot(BASE,ids=ids)
if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--full',action='store_true')
    ids=list(range(24)) if p.parse_args().full else FIRST
    sha='eabc9442072a67244603689e1c1e14cda6fad04b7fb7399c5250160fd3bd505a'
    run()
