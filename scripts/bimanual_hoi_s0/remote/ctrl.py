import json,sys
for r in sys.argv[1:]:
    last=None
    for l in open(f'runs/{r}/training_metrics.jsonl'):
        d=json.loads(l)
        if 'physical' not in d: continue
        if d['iteration']%500==0: 
            c=d.get('competence',{}); p=d['physical']; print(r,d['iteration'],'obj',round(p['object_tracking_reward'],3),'fail',p['task_failure'],'wm',round(d['world_model']['wm_loss'],3),'S',f"{c.get('survival',-1):.3g}",'lvl',round(c.get('level',-1),2),'s/it',round(d['iteration_seconds'],2))
        last=d
    c=last.get('competence')
    if c: print(' ',last['iteration'],'tol',[int(x) for x in c['tolerance_deg']]); print('  haz',[round(x,2) for x in c['hazard']]); print('  p',[round(x,2) for x in c['reset_probability']])
