"""sim_table.py LOG...: counts per group (case name without its hand number) of sim_local.sh's output."""
import collections, json, re, sys
import numpy as np
G = collections.defaultdict(list)
for f in sys.argv[1:]:
    for l in open(f):
        if l.startswith('{'): r = json.loads(l); G[re.sub(r'_?h\d+', '', r['name'])].append(r)
        elif 'Error' in l: print('!', l.strip()[:200])
for k, R in sorted(G.items()):
    a = [r['alone'] for r in R if r.get('alone')]; s = [r['shown'] for r in R if r.get('shown')]
    print(k or 'all', len(R), 'complete', sum(r.get('complete', False) for r in R), dict(collections.Counter(r['result'] for r in R)), *(['alone mm/deg median', np.median([(x['mm'], x['deg']) for x in a], 0).round(1).tolist(), 'max', np.max([(x['mm'], x['deg']) for x in a], 0).round(1).tolist()] if a else []),
          *(['shown median', np.median(s, 0).round(1).tolist(), 'max', np.max(s, 0).tolist()] if s else []), 'fell at s', [r['ran_s'] for r in R if r['result'] == 'lost'])
