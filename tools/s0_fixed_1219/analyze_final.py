"""Acceptance tables for a fixed-workspace Student evaluated by evalfinal.py, paired case by case with R8@R8 (the R8
run's eval/, same job ids and harness) and with the Teacher on the same harness (R8 run's eval/extra_teacher_e2.json).
Failure segments by the reference frame at failure: 230-270, 450-540, other. Kick recovery uses the R8
analyze_eval.py definitions (150 controls after a kick; recovered = 10 consecutive controls back in the band).
usage: python3 analyze_final.py EVALDIR  -> EVALDIR/analysis.json + EVALDIR/analysis.md"""
import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import jobs as J  # noqa: E402  (fixed-workspace copy; same E2 cases and ids as the R8 run)

R8E = Path('/home/ubuntu/dexgym/tools/s0_e2e_gt16_s1_1218/eval')
_spec = importlib.util.spec_from_file_location('r8_analyze', R8E.parent / 'analyze_eval.py')
A8 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(A8)
SEGS = (('230–270', 230, 270), ('450–540', 450, 540))
KICK_GROUPS = ('kick_linear', 'kick_angular', 'kick_linear_hard', 'kick_angular_hard', 'stress')


def load(edir, teacher=False):
    if teacher:
        cs = json.loads((R8E / 'extra_teacher_e2.json').read_text())
        return {c['id'] - 8_500_000: c for c in cs}
    cases = json.loads((edir / 'cases.json').read_text())
    tr = json.loads((edir / 'traces.json').read_text())
    for c in cases:
        c['trace'] = tr.get(str(c['id']))
    return {c['id'] - 8_000_000: c for c in cases if 8_000_000 <= c['id'] < 8_100_000}


def seg(c):
    if c['complete']:
        return None
    f = int(c['end_frame'])
    for name, a, b in SEGS:
        if a <= f <= b:
            return name
    return '其他'


def main():
    edir = Path(sys.argv[1])
    e2 = {j['index']: j for j in J.e2_jobs()}
    src = dict(D=load(edir), R8=load(R8E), Teacher=load(None, teacher=True))
    final = json.loads((edir / 'final.json').read_text())
    r8final = json.loads((R8E / 'final.json').read_text())
    an = dict(final=final)
    groups = defaultdict(lambda: {k: 0 for k in ('cases', 'D', 'R8', 'Teacher')})
    for i, j in e2.items():
        g = groups[j['group']]
        g['cases'] += 1
        for k, d in src.items():
            g[k] += int(bool(d[i]['complete']))
    an['groups'] = dict(groups)
    pair = {}
    for ref in ('R8', 'Teacher'):
        cnt = dict(both=0, only_D=0, only_ref=0, neither=0)
        diff = []
        for i, j in e2.items():
            a, b = bool(src['D'][i]['complete']), bool(src[ref][i]['complete'])
            cnt['both' if a and b else 'only_D' if a else 'only_ref' if b else 'neither'] += 1
            if not (a and b):
                diff.append(dict(index=i, group=j['group'], start_frame=int(j.get('frame', 0)),
                                 D=dict(complete=a, end_frame=int(src['D'][i]['end_frame']), ok=int(src['D'][i]['ok']),
                                        reason=src['D'][i]['reason']),
                                 ref=dict(complete=b, end_frame=int(src[ref][i]['end_frame']),
                                          ok=int(src[ref][i]['ok']), reason=src[ref][i]['reason'])))
        pair[ref] = dict(counts=cnt, disagreements=diff)
    an['paired'] = pair
    segs = {}
    for k, d in src.items():
        s = defaultdict(list)
        for i in e2:
            n = seg(d[i])
            if n:
                s[n].append(dict(index=i, group=e2[i]['group'], end_frame=int(d[i]['end_frame'])))
        segs[k] = {n: s.get(n, []) for n in ('230–270', '450–540', '其他')}
    an['fail_segments'] = segs
    rec = defaultdict(dict)
    for k, d in src.items():
        for g in KICK_GROUPS:
            evs = []
            for i, j in e2.items():
                if j['group'] == g and d[i].get('trace'):
                    evs += A8.kick_events(j, d[i]['trace'])
            if evs:
                rec[g][k] = A8.summarize_kicks(evs)
    an['kick_recovery'] = dict(rec)
    an['r8_final_E3'] = r8final.get('E3')
    an['r8_repeat_variance'] = r8final.get('repeat_variance')
    (edir / 'analysis.json').write_text(json.dumps(an, indent=1, default=float))
    md = []
    P = md.append
    gate = final['gate']
    P(f"# 正式验收：{final['ckpt']}\n")
    P(f"门槛判定：E1 {'通过' if gate['E1'] else '未过'} · E2 {final['E2']['complete']}/185（门槛 ≥ {final['E2']['threshold']}）"
      f"{'通过' if gate['E2'] else '未过'} · E3 {'通过' if gate['E3'] else '未过'} → **{'通过' if gate['pass'] else '未通过'}**\n")
    P(f"E1：完成 {final['E1']['complete']}，末拍达标 {final['E1']['final_ok']}，达标拍 {final['E1']['ok']}/944，"
      f"位置 {final['E1']['pos_rms']:.2f} mm，旋转 {final['E1']['rot_rms']:.2f}°\n")
    P('## E2 分组完成数（同框架）\n')
    P('| 组 | 例数 | D | R8@R8 | Teacher |')
    P('| --- | ---: | ---: | ---: | ---: |')
    for g, v in groups.items():
        P(f"| {g} | {v['cases']} | {v['D']} | {v['R8']} | {v['Teacher']} |")
    tot = {k: sum(v[k] for v in groups.values()) for k in ('cases', 'D', 'R8', 'Teacher')}
    P(f"| 合计 | {tot['cases']} | {tot['D']} | {tot['R8']} | {tot['Teacher']} |\n")
    P('## 逐例配对\n')
    P('| 参照 | 都完成 | 只有 D 完成 | 只有参照完成 | 都失败 |')
    P('| --- | ---: | ---: | ---: | ---: |')
    for ref, v in pair.items():
        c = v['counts']
        P(f"| {ref} | {c['both']} | {c['only_D']} | {c['only_ref']} | {c['neither']} |")
    P('\nD 未完成或与 R8 不一致的例（组 · 起始帧 · D 终止参考帧/原因 · R8 终止参考帧/原因）：\n')
    for x in pair['R8']['disagreements']:
        P(f"- #{x['index']} {x['group']} · 起 {x['start_frame']} · D {'完成' if x['D']['complete'] else '失败@' + str(x['D']['end_frame']) + ' ' + x['D']['reason']}"
          f" · R8 {'完成' if x['ref']['complete'] else '失败@' + str(x['ref']['end_frame']) + ' ' + x['ref']['reason']}")
    P('\n## 失败段落（终止时的参考帧）\n')
    P('| 段落 | D | R8@R8 | Teacher |')
    P('| --- | ---: | ---: | ---: |')
    for n in ('230–270', '450–540', '其他'):
        P(f"| {n} | {len(segs['D'][n])} | {len(segs['R8'][n])} | {len(segs['Teacher'][n])} |")
    P('\n## 受推恢复（E2 推扰组，推后 150 拍；恢复 = 连续 10 拍回到 10 mm / 15° 带内）\n')
    P('| 组 | 来源 | 推次 | 出带 | 出带后恢复 | 恢复拍数中位 | 峰值旋转中位 ° |')
    P('| --- | --- | ---: | ---: | ---: | ---: | ---: |')
    for g, d in rec.items():
        for k, v in d.items():
            f = lambda x: '—' if x is None else f'{x:.1f}'
            P(f"| {g} | {k} | {v['kicks']} | {v['left_band']} | {v['recovered_after_leaving']} | {f(v['recover_steps_median'])} | {f(v['peak_rot_median'])} |")
    P('\n## E3（原协议 5 模式，23 例）\n')
    P('| 模式 | D 完成 · 达标拍 | R8@R8 完成 · 达标拍 |')
    P('| --- | ---: | ---: |')
    for m, v in final['E3'].items():
        r = (r8final.get('E3') or {}).get(m, {})
        P(f"| {m} | {v['complete']} · {v['ok']:,} | {r.get('complete', '—')} · {r.get('ok', 0):,} |")
    P('\n## 重复运行方差（E1 + multi_start + stress，第 0 次为门槛运行）\n')
    P('| 组 | D 各次完成 | D 翻转例数 | R8@R8 各次完成 | R8 翻转例数 |')
    P('| --- | --- | ---: | --- | ---: |')
    rv, r8v = final['repeat_variance']['groups'], (r8final.get('repeat_variance') or {}).get('groups', {})
    for g, v in rv.items():
        w = r8v.get(g, {})
        P(f"| {g} | {v['complete_per_run']} | {v['cases_flipping']} | {w.get('complete_per_run', '—')} | {w.get('cases_flipping', '—')} |")
    (edir / 'analysis.md').write_text('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
