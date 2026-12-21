import os, sys, json, numpy as np
sys.path.insert(0, os.environ['S1ROOT'])
import jobs as J
H = os.environ['S1ROOT']
WIN, SUST = 150, 10
e2 = {j['index']: j for j in J.e2_jobs()}
S = json.load(open(H + '/eval/traces.json'))
T = {c['id'] - 8_500_000: c['trace'] for c in json.load(open(H + '/eval/extra_teacher_e2.json'))}
def ev(job, tr):
    pos, rot = np.asarray(tr['pos']), np.asarray(tr['rot']); ib = (pos <= 10) & (rot <= 15); n = len(ib)
    f = int(job.get('frame', 0)); steps = sorted(int(k['step']) for k in job.get('kicks', ()))
    out = []
    for j, s in enumerate(steps):
        i0 = s - f
        if i0 >= n or i0 < 1: continue
        stable = i0 >= SUST and ib[i0 - SUST:i0].all()
        end = min(n, i0 + WIN, *(st - f for st in steps[j + 1:]))
        seg = ib[i0:end]; left = bool((~seg).any()); rec = None
        if left:
            first = int(np.argmax(~seg)); run = 0
            for t in range(first, len(seg)):
                run = run + 1 if seg[t] else 0
                if run >= SUST: rec = t - SUST + 1; break
        short = end - i0 < WIN and end == n
        out.append(dict(stable=stable, left=left, rec=rec, short=short, peak=float(rot[i0:end].max())))
    return out
for name, groups in (('kick 四组', ('kick_linear', 'kick_angular', 'kick_linear_hard', 'kick_angular_hard')), ('stress', ('stress',))):
    for who, src in (('Student', lambda i: S[str(8_000_000 + i)]), ('Teacher', lambda i: T[i])):
        E = [e for i, j in e2.items() if j['group'] in groups for e in ev(j, src(i))]
        st = [e for e in E if e['stable']]; L = [e for e in st if e['left']]; R = [e['rec'] for e in L if e['rec'] is not None]
        nr = [e for e in L if e['rec'] is None]
        print(name, who, 'events', len(E), 'stable-before', len(st), 'left', len(L), 'recovered', len(R),
              'rec median', np.median(R) if R else None, 'not rec: short-window', sum(e['short'] for e in nr), 'other', sum(not e['short'] for e in nr),
              'peak rot median %.1f' % np.median([e['peak'] for e in st]))
