"""Read-only postflight for a cloud L4 round. Only run on trusted self-produced checkpoints."""
import argparse
import collections
import hashlib
import json
import math
from pathlib import Path
import numpy as np

def read(p):
    return json.loads(p.read_text())

def check_data(run, r):
    d = run / 'data' / f'r{r:02d}'
    jobs = {j['id']: j for j in read(d/'jobs.json')}
    segments = {s['id']: s for s in read(d/'segments.json')}
    assert segments.keys() == jobs.keys()
    labels = collections.Counter()
    seen = collections.Counter()
    by_profile = collections.Counter()
    shards = sorted(d.glob('shard.*.npz'))
    assert shards
    for shard in shards:
        with np.load(shard, allow_pickle=False) as z:
            m = z['job']
            a = z['a_t']
            assert a.shape == (len(m), 52) and np.isfinite(a).all(), shard.name
            w = z['warm'].astype(bool)
            t = z['teacher'].astype(bool)
            assert w.shape == t.shape == m.shape
            if r==0:
                assert not w.any() and t.all(), shard.name
            labels.update(rows=len(m), live=int((~w).sum()), warm=int(w.sum()),
                          teacher=int(t[~w].sum()))
            seen.update(map(int, m[~w]))
    for i,j in jobs.items():
        n = segments[i]['steps']
        assert n == seen[i] and j['beta'] == [1.,.5,.25,0.][r], i
        by_profile[j['camera']['profile']] += n
    assert sum(by_profile.values()) == labels['live']
    return dict(shards=len(shards), segments=len(jobs), by_profile=by_profile, **labels)

def check_round(run, r):
    import torch
    torch.set_num_threads(1)
    d = run/'rounds'
    student = d / f'r{r:02d}.student.pt'
    ck = torch.load(d/f'r{r:02d}.pt', weights_only=False, map_location='cpu')
    ex = torch.load(student, weights_only=False, map_location='cpu')
    cfg = read(run/'config.json')
    result = read(d/f'r{r:02d}.dev.json')
    summary, cases = result['summary'],result['cases']
    assert ck['config']==cfg and ck['round']==r==ex['round']==summary['round']
    assert ex['source_sha256']==cfg['init_sha256'] and ex['teacher_sha256']==cfg['teacher_sha256']
    assert ck['rows']==summary['total']
    assert ck['state'].keys()==ex['state'].keys()
    for k,v in ck['state'].items():
        assert torch.isfinite(v).all() and torch.equal(v,ex['state'][k]),k
    opt=ck['opt']['state']
    updates=sorted({int(x['step']) for x in opt.values()})
    assert updates==[(r+1)*cfg['params']['steps']]
    hist=summary['train']
    assert hist[-1]['step']==cfg['params']['steps']
    assert all(math.isfinite(x[k]) for x in hist for k in ['mse','grad','loss'])
    jobs={j['id']:j for j in read(run/'dev_jobs.json')}
    assert len(jobs)==len(cases)==24 and set(jobs)=={c['id'] for c in cases}
    assert all(c['mode']=='live' and not c['beta'] and not c['teacher_frac'] for c in cases)
    def metrics(group):
        return dict(n=len(group),complete=sum(c['complete'] for c in group),
                    complete_final=sum(c['complete'] and c['final_ok'] for c in group),
                    steps=sum(c['steps'] for c in group),ok=sum(c['ok'] for c in group),
                    planned=sum(jobs[c['id']]['camera']['steps'] for c in group))
    dev={'all':metrics(cases)}
    for p in cfg['profiles']:
        dev[p]=metrics([c for c in cases if jobs[c['id']]['camera']['profile']==p])
    return dict(round=r,step=updates[0],optimizer_states=len(opt),tensors=len(ck['state']),
                sha256=hashlib.sha256(student.read_bytes()).hexdigest(),dev=dev,summary=summary)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('run',type=Path)
    p.add_argument('r',type=int)
    p.add_argument('check',choices=['data','round'])
    a=p.parse_args()
    if not __debug__:
        raise RuntimeError('assertions must be enabled')
    result=(check_data if a.check=='data' else check_round)(a.run,a.r)
    print(json.dumps(result,allow_nan=False,indent=2))
