"""Use raw in-band flags for the W06 paired diagnostic, preserving the historical summary separately."""
from pathlib import Path
from statistics import median
import json,csv,hashlib
from collections import Counter
D=Path('w06')
dest=Path('results')
dest.mkdir(exist_ok=True)
read=lambda name:json.loads((D/name).read_bytes())
summary=read('summary.json')
for name,h in summary['meta']['outputs'].items():
    assert hashlib.sha256((D/name).read_bytes()).hexdigest()==h
bank=read('bank.json')
assert bank['keep']==json.loads((Path('bank.json') if Path('bank.json').is_file() else Path('../bank.json')).read_bytes())['keep']
assert len(bank['keep'])==104 and summary['meta']['profile']=='load'
assert all(max(s['pre_pos_mm'])<=10 and max(s['pre_rot_deg'])<=15 for s in bank['checks'])
assert all(s['copies']==11 and s['valid']>0 for s in read('forks.json'))
modes=('live','freeze_cur','freeze_obj','teacher')
pushes=('none','lin10','ang10','ang25')
raw=read('cases.json')
by={(r['snap'],r['push'],r['mode']):r for r in raw}
assert len(by)==len(raw)==104*4*4
def row(r):
    t=r['trace']
    band=t['in_band']
    assert len(band)==r['steps']<=150 and abs(r['effective_mu']-.22)<1e-6
    assert (r['teacher_frac']==int(r['mode']=='teacher') if r['steps'] else True)
    first=next((i for i,x in enumerate(band) if not x),None)
    back=next((i for i in range(first+1,len(band)-9) if all(band[i:i+10])),None) if first is not None else None
    return dict(snap=r['snap'],frame=r['cursor'],push=r['push'],mode=r['mode'],steps=r['steps'],reason=r['reason'],
        first=first,back=back,out=first is not None,recovered=back is not None,delay=back-first if back is not None else None,
        full=r['steps']==150,final10=(len(band)==150 and all(band[-10:])),d_pos=r.get('d_pos'),d_rot=r.get('d_rot'))
table={k:row(r) for k,r in by.items()}
med=lambda a: median(b) if (b:=[x for x in a if x is not None]) else None
def main():
    result={}
    for p in pushes:
        d=result[p]={}
        for m in modes:
            group=[table[i,p,m] for i in range(104)]
            c={key:sum(r[key] for r in group) for key in ('out','recovered','full','final10')}
            c['delay_median']=med(r['delay'] for r in group)
            c['early_without_recovery']=sum(not r['full'] and r['out'] and not r['recovered'] for r in group)
            c['no_push_stable']=sum(not table[i,'none',m]['out'] and table[i,'none',m]['full'] for i in range(104))
            controlled=[table[i,p,m] for i in range(104) if not table[i,'none',m]['out'] and table[i,'none',m]['full']]
            c['out_given_stable']=sum(r['out'] for r in controlled)
            c['back_given_stable']=sum(r['recovered'] for r in controlled)
            d[m]=c
        for m in modes[1:]:
            pairs=[(table[i,p,'live'],table[i,p,m]) for i in range(104)]
            both=[(a,b) for a,b in pairs if a['out'] and b['out']]
            c=dict(both_out=len(both),live_rec=sum(a['recovered'] for a,b in both),other_rec=sum(b['recovered'] for a,b in both),
                only_live_final10=sum(a['final10'] and not b['final10'] for a,b in pairs),
                only_other_final10=sum(not a['final10'] and b['final10'] for a,b in pairs))
            if p!='none':
                key='d_pos' if p=='lin10' else 'd_rot'
                eligible=[(a,b) for i,(a,b) in enumerate(pairs) if min(a['steps'],b['steps'],table[i,'none','live']['steps'],table[i,'none',m]['steps'])>=50]
                change=[b[key]-a[key] for a,b in eligible]
                c.update(full_50=len(change),gain_med=med(change),better=sum(q>0 for q in change),worse=sum(q<0 for q in change))
            clean=[(a,b) for i,(a,b) in enumerate(pairs)
                   if all(table[i,'none',z]['full'] and not table[i,'none',z]['out'] for z in ('live',m))]
            c['common_clean']=dict(n=len(clean),live_left=sum(a['out'] for a,b in clean),
                    live_back=sum(a['recovered'] for a,b in clean),
                    other_left=sum(b['out'] for a,b in clean),other_back=sum(b['recovered'] for a,b in clean),
                    live_final=sum(a['final10'] for a,b in clean),other_final=sum(b['final10'] for a,b in clean),
                    both_left=sum(a['out'] and b['out'] for a,b in clean),
                    both_left_live_back=sum(a['recovered'] and b['out'] for a,b in clean),
                    both_left_other_back=sum(b['recovered'] and a['out'] for a,b in clean))
            d['live_vs_'+m]=c
    # Extra paired diagnostic only. Condition on clean baselines, then on a
    # shared off-band observation after the last impulse (zero-based index n).
    trio=('live','freeze_obj','teacher')
    clean=[i for i in range(104) if all(table[i,'none',m]['full'] and not table[i,'none',m]['out'] for m in trio)]
    for p,n in [('lin10',10),('ang10',10),('ang25',25)]:
        eligible=[i for i in clean if all(table[i,p,m]['steps']>n and not by[i,p,m]['trace']['in_band'][n] for m in trio)]
        def stable(ids):
            return {m:[i for i in ids if table[i,p,m]['final10']] for m in trio}
        result[p]['matched_three']=dict(last_impulse_trace_index=n,clean=clean,clean_final10=stable(clean),
                all_out_after_push=eligible,all_out_final10=stable(eligible))
    (dest/'w06_exact.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    with (dest/'w06_cases.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(next(iter(table.values()))))
        w.writeheader();w.writerows(table.values())
    print('W06',len(table),'OK')
if __name__=='__main__':main()
