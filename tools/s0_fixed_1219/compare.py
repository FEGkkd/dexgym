"""Comparison tables (markdown) from evals/<name>/summary.json and the runs' dev files.
usage: python3 compare.py NAME[=DEVJSON] ... > evals/COMPARE.md"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
items = []
for a in sys.argv[1:]:
    name, _, dev = a.partition('=')
    s = json.loads((HERE / 'evals' / name / 'summary.json').read_text())
    d = json.loads(Path(dev).read_text())['score'] if dev else None
    items.append((name, s, d))
P = print


def row(cells):
    P('| ' + ' | '.join(str(c) for c in cells) + ' |')


names = [n for n, _, _ in items]
P('## dev 与 E1\n')
row(['指标'] + names)
row(['---'] + ['---:'] * len(names))
row(['dev 完成 / 达标拍 / 旋转 RMSE'] + [f'{d["complete"]}/24 · {d["ok"]:,} · {d["rot_rmse"]:.2f}°' if d else '—' for _, _, d in items])
row(['E1 完成（3 次）'] + [' '.join('✓' if e['complete'] and e['final_ok'] else '✗' for e in s['E1']) for _, s, _ in items])
row(['E1 达标拍（3 次）'] + ['/'.join(str(e['ok']) for e in s['E1']) for _, s, _ in items])
row(['E1 位置 / 旋转 RMS'] + [f'{s["E1"][0]["pos_rms"]:.2f} mm · {s["E1"][0]["rot_rms"]:.2f}°' for _, s, _ in items])
P('\n## E3（23 例：nominal 1 + offset_hard 6 + kick_angular_hard 16）完成数 · 达标拍\n')
modes = list(items[0][1]['E3'].keys())
row(['模式'] + names)
row(['---'] + ['---:'] * len(names))
for m in modes:
    if m == 'gate':
        continue
    row([m] + [f'{s["E3"][m]["complete"]} · {s["E3"][m]["ok"]:,}' for _, s, _ in items])
row(['原协议依赖性判定'] + [f'{"通过" if s["E3"]["gate"]["pass"] else "未通过"}（达标拍降 {s["E3"]["gate"]["ok_drop_frac"]:.0%}）' for _, s, _ in items])
P('\n## 外参误差（只作用于当前手物点云）\n')
P('nominal：每档 6 个方向（3 轴 × 正负），格内为完成数 / 6 · 平均达标拍。旋转中心 cam 为假设光心 (0,−0.60,0.45) m（距 c_A 约 0.77 m），cA 为工作区中心。\n')
levels = [('平移 3 mm', 't', '3mm'), ('平移 5 mm', 't', '5mm'), ('平移 10 mm', 't', '10mm')]
for deg in ('0.25', '0.5', '1.0', '2.0'):
    levels += [(f'旋转 {deg}° @cam', 'r', f'{deg}deg@cam'), (f'旋转 {deg}° @cA', 'r', f'{deg}deg@cA')]
row(['档'] + names)
row(['---'] + ['---:'] * len(names))
for lab, kind, suf in levels:
    cells = []
    for _, s, _ in items:
        rs = [v for k, v in s['EXT'].items() if k[0] == kind and k.endswith(suf) and (kind == 'r' or k[3:] == suf)]
        cells.append(f'{sum(v["complete"] for v in rs)}/{len(rs)} · {np.mean([v["ok"] for v in rs]):.0f}')
    row([lab] + cells)
P('\noffset_hard 6 例，每个方向单独计，格内为完成数 / 36（6 方向 × 6 例）：\n')
row(['档'] + names)
row(['---'] + ['---:'] * len(names))
for lab, suf in (('平移 5 mm', 'mm'), ('旋转 1° @cam', 'deg@cam')):
    cells = []
    for _, s, _ in items:
        rs = [v for k, v in s['EXT_hard'].items() if k.endswith(suf)]
        cells.append(f'{sum(v["complete"] for v in rs)}/{sum(v["cases"] for v in rs)}')
    row([lab] + cells)
P('\n## M3 单步干预（Student 自己的 E1 闭环，每 10 拍，k ≥ 20）\n')
P('配对余弦 = cos(ΔStudent, ΔTeacher) 同一扰动；错配 = 不同扰动；增益 = |ΔS|/|ΔT|；正反余弦 = cos(Δ(+), Δ(−))，越接近 −1 越能区分方向。\n')
row(['干预', '读数'] + names)
row(['---', '---'] + ['---:'] * len(names))
for key, lab in (('obj_trans5mm', '当前物体 ±5 mm'), ('obj_rot10deg', '当前物体 ±10°'), ('tgt_trans5mm', '目标 ±5 mm'),
                 ('tgt_rot10deg', '目标 ±10°')):
    for f, fl in (('matched_cos_median', '配对余弦'), ('mismatched_cos_median', '错配余弦'), ('gain_median', '增益'),
                  ('student_pm_cos_median', 'Student 正反余弦'), ('teacher_pm_cos_median', 'Teacher 正反余弦')):
        row([lab, fl] + [f'{s["CF"][key][f]:.2f}' for _, s, _ in items])
P('\n## W06 有限纠偏（104 个 Teacher 稳定快照分叉，150 拍）\n')
P('推力在前 n 拍每拍施加一次：lin10 = 0.2 m/s × 10，ang10 = 4 rad/s × 10，ang25 = 4 rad/s × 25。'
  '“新增误差”= 前 50 拍（有推 − 无推）平均；“实时优于冻结”= (冻结新增 − 实时新增) > 0 的快照数，后为中位差。\n')
row(['推力', '读数'] + names + ['Teacher'])
row(['---', '---'] + ['---:'] * (len(names) + 1))
for push in ('lin10', 'ang10', 'ang25'):
    t = items[0][1]['W06'][push]['teacher']
    for lab, fn in (
            ('实时：未出带/恢复/未恢复/终止', lambda o: '/'.join(str(o['recovery'].get(k, 0)) for k in ('never_out', 'recovered', 'not_recovered', 'terminated'))),
            ('实时新增误差 mm · °', lambda o: f'{o["new_pos_mm_median"]:.2f} · {o["new_rot_deg_median"]:.2f}')):
        row([push, lab] + [fn(s['W06'][push]['live']) for _, s, _ in items] + [fn(t)])
    for fz in ('freeze_obj', 'freeze_cur'):
        row([push, f'冻结 {fz} 终止数'] + [str(s['W06'][push][fz]['recovery'].get('terminated', 0)) for _, s, _ in items] + ['—'])
        row([push, f'实时优于 {fz}（位置 · 旋转）/104'] + [
            f'{g["pos_improved"]} · {g["rot_improved"]}（{g["pos_median"]:+.2f} mm · {g["rot_median"]:+.2f}°）'
            for g in (s['W06'][push][f'gain_live_vs_{fz}'] for _, s, _ in items)] + ['—'])
P('\n无推力时：冻结物体出带 / 终止：' + '；'.join(
    f'{n} {s["W06"]["lin10"]["no_push"]["freeze_obj"]["out_of_band"]}/{s["W06"]["lin10"]["no_push"]["freeze_obj"]["terminated"]}'
    for n, s, _ in items) + '（实时均为 0–1 次出带）。')
