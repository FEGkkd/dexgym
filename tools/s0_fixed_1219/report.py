"""Write runs/<group>/README.md from logs/rounds.jsonl (+ the group's evals/<group>_r04/summary.json if present).
usage: python3 report.py runs/S1-D_s1000 [evals/S1-D_r04]"""
import json
import subprocess
import sys
from pathlib import Path

run = Path(sys.argv[1])
ev = Path(sys.argv[2]) if len(sys.argv) > 2 else None
rows = [json.loads(l) for l in open(run / 'logs/rounds.jsonl')]
r0 = rows[0]


def du(p):
    try:
        return subprocess.run(['du', '-sh', str(p)], capture_output=True, text=True).stdout.split()[0]
    except Exception:
        return '?'


L = [f'# {run.name}', '',
     f'arch {r0["arch"]}，初始化种子 {r0["init_seed"]}，参数 {r0["params"]:,}（视觉 {r0["vis_params"]:,}）。'
     f'预登记见 `../PREREG.md`。代码 `tools/s0_fixed_1219/`（`model.py`、`dagger.py`、`train.py`、`pool.py`、`gpu_collect.py`）。',
     '', '## 每轮记录', '',
     '| 轮 | beta | 任务种子 | 采集帧 / 存储帧 | 采集 s | GPU 采样 fps | 训练步 | 批量 | 训练 s | s/步 | 峰值显存 GB | 末段 loss | dev 完成 | dev 达标拍 | dev 旋转 RMSE | 新增磁盘 | 网格出界帧（手/物/目标） | 最小余量 mm |',
     '| ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |']
for r in rows:
    g = r.get('gpu') or {}
    c = r['coverage']
    L.append(f'| R{r["round"]} | {r["beta"]} | {r["task_seed"]} | {r["frames"]:,} / {r["stored"]:,} | {r["collect_sec"]} | '
             f'{g.get("fps", "—")} | {r["train_steps"]} | {r["batch"]} | {r["train_sec"]} | '
             f'{r["train_sec"] / r["train_steps"]:.3f} | {r["gpu_peak_gb"]} | {r["train"]["loss"]:.5f} | '
             f'{r["dev"]["complete"]}/24 | {r["dev"]["ok"]:,} | {r["dev"]["rot_rmse"]:.2f}° | '
             f'{r["disk_bytes_round"] / 2 ** 30:.2f} GB | {c["out_frames"]["hand"]}/{c["out_frames"]["obj"]}/'
             f'{c["out_frames"]["tgt"]} | {c["min_margin_mm"]} |')
L += ['', f'R0 链接 R8 run 的 `data/r00`（不计新增磁盘）。目录当前占用：`data/` {du(run / "data")}，`rounds/` {du(run / "rounds")}。'
      f'累计数据 {rows[-1]["total"]:,} 帧，主机内存中 {rows[-1]["data_host_gb"]} GB。', '']
if ev and (ev / 'summary.json').exists():
    s = json.loads((ev / 'summary.json').read_text())
    L += [f'## R4 评测（`{ev}`）', '', '```json', json.dumps({k: v for k, v in s.items() if k != 'W06'}, indent=1)[:6000],
          '```', '']
(run / 'README.md').write_text('\n'.join(L))
print('\n'.join(L))
