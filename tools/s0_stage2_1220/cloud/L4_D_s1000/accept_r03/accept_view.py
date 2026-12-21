"""Standalone static report, built from exact counts including terminated branches."""
import json
from pathlib import Path
import csv
d=Path('results')
s=json.loads((d/'acceptance.json').read_bytes())
w=json.loads((d/'w06_exact.json').read_bytes())
tr=json.loads(Path('w06/cases.json').read_bytes())
profiles=['mixed','normal','busy','load','teacher']
cn=['均衡主面板','normal','busy','load','gt16']
modes=['live','freeze_obj','freeze_cur','teacher']
label=['实时点云','冻结物体几何','冻结整幅点云','特权 Teacher']
colors=['#00675f','#b76410','#b62749','#405bb2']
def tbl(keys,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+str(t)+'</th>' for t in keys)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(x)+'</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table></div>'
def bar(n,total):
    return '<div class="bar"><span style="width:%.1f%%"></span></div>'%(100*n/total)
html="""<!doctype html><html lang="zh"><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>S0 · L4 R3 闭环验收</title>
<style>*{box-sizing:border-box}body{background:#f4f6f6;font:16px/1.65 'Microsoft YaHei',sans-serif;color:#172f38;margin:auto;max-width:1100px;padding:28px 18px 72px;font-variant-numeric:tabular-nums}header{border-top:5px solid #00675f;padding:24px 6px}p,small{color:#44606e}h1{font-size:clamp(25px,4vw,40px);letter-spacing:-.035em;margin:6px 0}h2{margin:0 0 12px;font-size:22px}section{background:white;border:1px solid #d8e2e2;border-radius:14px;margin:16px 0;padding:24px}.tiny{letter-spacing:.08em;font-size:14px;color:#00675f;font-weight:700}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;font-size:15px;white-space:nowrap}td,th{text-align:right;border-bottom:1px solid #e4ebeb;padding:8px}th{background:#edf4f3;color:#245154}td:first-child,th:first-child{text-align:left}.bar{width:100px;background:#dfeaea;height:8px;border-radius:4px;display:inline-block;overflow:hidden}.bar span{display:block;height:100%;background:#14857b}summary{cursor:pointer;color:#0b5350;font-weight:700;padding:10px 4px}details{border-top:1px solid #d8e2e2;padding:4px 0}svg{width:100%;height:auto}.legend{display:flex;gap:16px;flex-wrap:wrap;font-weight:600;font-size:14px}strong{color:#00675f}details[open] summary{background:#f3f7f7}small{font-size:14px}@media(max-width:700px){section{padding:13px}body{padding:15px 9px}td,th{padding:6px;font-size:13px}.legend{gap:8px}}</style>
<header><div class="tiny">S0　/　D435 单视角仿真　/　摩擦 0.22　/　50 Hz</div><h1>L4 R3 闭环验收</h1>冻结 L4 R3 Student，与使用物体真值的 gt16@53000 对照。</header>"""
L=s['E2']['load']; E=s['E3']['load']
html+=f"""<section><h2>01　能否完成操作</h2><p>load 完成 <strong>{L['complete']}/185</strong>，其中 {L['complete_final_ok']} 例完成且末拍达标。每拍位置误差不超过 10 mm、旋转误差不超过 15° 才计达标。分母包含提前终止后未执行的拍数和额外停留，达标拍按原方案扣除参考开始前的额外停留。</p>"""
html+=tbl(['评测条件','完成 / 185','完成且末拍达标','达标拍 / 计划拍','达标比例','完成比例'],[[n,x['complete'],x['complete_final_ok'],f"{x['ok']:,} / {x['planned_steps']:,}",f"{100*x['ok_per_planned']:.1f}%",bar(x['complete'],185)] for n,p in zip(cn,profiles) for x in [s['E2'][p]]])
html+='<p>主面板按案例编号轮流取三档，另列每档 185 例。Teacher 不读相机。完成门槛 156 例，期望 170 例。</p><details><summary>分组完成数</summary>'
html+=tbl(['分组','样本数']+cn,[[g,x['cases']]+[s['E2'][p]['groups'][g]['complete'] for p in profiles] for g,x in L['groups'].items()])
html+='</details><details><summary>复跑与 load 未完成的案例</summary><p>原试验和两次复跑保持物理参数和扰动不变，更换相机种子。每格为三次完成数。</p>'
html+=tbl(['条件','标准 / 1','多起点 / 34','压力测试 / 40'],[[n]+['、'.join(map(str,s['repeat'][p][k]['complete_per_run'])) for k in ('nominal','multi_start','stress')] for p,n in zip(profiles,cn)])
with open(d/'acceptance_cases.csv',encoding='utf-8-sig',newline='') as fp:
    cases=list(csv.DictReader(fp))
with open(d/'acceptance_events.csv',encoding='utf-8-sig',newline='') as fp:
    events=list(csv.DictReader(fp))
fail=[]
for i in L['failed_indices']:
    a=next(x for x in cases if x['suite']=='E2' and x['profile']=='load' and int(x['case_index'])==i)
    ev=[e for e in events if e['suite']=='E2' and e['profile']=='load' and int(e['case_index'])==i]
    pre='无推扰' if not ev else '推扰前终止' if ev[0]['observed']!='True' else '推前稳定' if ev[0]['stable']=='True' else '推前已偏离'
    status={'dropped':'掉落','tracking':'跟踪超限'}.get(a['reason'],a['reason'])
    fail.append([i,a['group'],a['frame'],a['end_frame'],a['steps'],status,pre])
html+='<p>load 主试验中的未完成案例。参考帧已扣除额外停留，和控制步数分开统计。</p>'
html+=tbl(['编号','分组','起始帧','终止帧','已执行拍数','终止原因','第一次推扰'],fail)
html+='</details></section><section><h2>02　策略是否依赖点云更新</h2><p>同一批 23 例，手部本体反馈和手部参考正常更新。下表是完成数，括号内为达标拍总数。</p>'
html+=tbl(['观测条件']+cn[:4],[[name]+[f"{s['E3'][p][m]['complete']}（{s['E3'][p][m]['ok']:,}）" for p in profiles[:4]] for name,m in zip(['实时点云','冻结当前点云','冻结完整目标','只冻结目标位置'],('live','freeze_cur','freeze_tgt','freeze_tgt_pos'))])
html+='<p>从第 0 拍冻结整幅点云检验策略是否依赖实时视觉。要判断推扰后的效果，还需从推扰时刻单独冻结，并保留此前的观察历史。</p></section>'
html+='<section><h2>03　推扰后能否恢复</h2><p>表中出界及恢复只统计推扰前连续 10 拍均达标的事件。出界后，连续 10 拍重新达标才算恢复。观察到下一次推扰、轨迹结束或 150 拍窗口结束。一次轨迹可包含多次推扰。</p>'
html+=tbl(['条件','类型','已观察','推前稳定','出界','已恢复','恢复起点中位拍'],[[cn[i],name,g['all']['kicks'],a['kicks'],a['left_band'],a['recovered_after_leaving'],a['recover_steps_median'] if a['recover_steps_median'] is not None else '—'] for i in (3,4,0,1,2) for key,name in [('kick','单次推扰'),('stress','多次推扰')] for g in [s['kicks'][profiles[i]][key]] for a in [g['stable']]])
html+='</section><section><h2>04　从同一状态重新施加推扰</h2><p>W06 从同一组 104 个稳定快照分叉。曲线显示每拍仍在运行且达标的分叉数。已终止的分叉保留在分母中。首拍动作后开始连续施加速度增量。阴影为施加增量的时段。</p><div class="legend">'+''.join(f'<span style="color:{c}">━ {l}</span>' for l,c in zip(label,colors))+'</div>'
for key,title,num in [('ang25','连续 25 拍角速度推扰',25),('ang10','连续 10 拍角速度推扰',10),('lin10','连续 10 拍线速度推扰',10),('none','无扰对照',0)]:
    html+=f'<details{" open" if key=="ang25" else ""}><summary>{title}</summary>'
    html+='<svg role="img" aria-label="各时刻达标分叉数" viewBox="0 0 940 310" font-size="15" fill="#506970">'
    html+=f'<rect x="60" y="22" width="{num*5.65}" height="236" fill="#fbf0dc"/>'
    for val in (0,26,52,78,104):
        y=258-val*236/104
        html+=f'<path d="M60 {y}H908" stroke="#d3dddd"/><text x="50" text-anchor="end" y="{y+5}">{val}</text>'
    for k in (0,25,50,75,100,125,150):
        html+=f'<text x="{60+k*5.65}" text-anchor="middle" y="281">{k}</text>'
    html+='<text x="480" text-anchor="middle" y="306">分叉后控制拍</text>'
    for m,c in reversed(list(zip(modes,colors))):
        rows=[r['trace']['in_band'] for r in tr if r['push']==key and r['mode']==m]
        assert len(rows)==104
        values=[sum(t<len(row) and row[t] for row in rows) for t in range(150)]
        points=' '.join(f'{60+(i+1)*5.65:.1f},{258-v*236/104:.1f}' for i,v in enumerate(values))
        html+=f'<polyline points="{points}" fill="none" stroke="{c}" stroke-width="2.8" stroke-linejoin="round"/>'
    html+='</svg>'
    html+=tbl(['条件','跑满 150 拍','曾出界','出界后恢复','末 10 拍连续达标'],[[l,v['full'],v['out'],v['recovered'],v['final10']] for l,m in zip(label,modes) for v in [w[key][m]]])
    html+='</details>'
html+='<h2 style="margin-top:24px">三组都被推出阈值后，谁能稳定回来</h2><p>补充配对分析。只选实时、冻结物体、Teacher 无扰时 150 拍都达标，且最后一次速度增量作用一拍后三组都超差的起点。下表统计其中最终连续 10 拍达标的数量。各行是不同的子集。</p>'
html+=tbl(['扰动','共同超差','实时点云','冻结物体几何','Teacher'],[[title,len(u['all_out_after_push'])]+[len(u['all_out_final10'][m]) for m in ('live','freeze_obj','teacher')] for k,title in [('lin10','线速度 10 拍'),('ang10','角速度 10 拍'),('ang25','角速度 25 拍')] for u in [w[k]['matched_three']]])
html+='<p>冻结物体几何时只锁定模拟相机看到的方块位姿，手部运动、遮挡和相机时序继续变化。冻结整幅点云则复用分叉时刻的观测。各曲线使用同一组状态，不代表 104 条独立人类轨迹。</p></section><small>S0 · 单轨迹闭环仿真。所有数据嵌入本地报告，未连接真机。</small></html>'
(d/'L4_R3_E23.html').write_text(html,encoding='utf-8')
