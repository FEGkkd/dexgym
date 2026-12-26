"""What a recorded take6 run did, above all in the four stretches where the simulated drops begin.
read_run.py [RUN_DIR] [--package BUNDLE.npz]     RUN_DIR: default the newest one in ~/.local/state/dex-sim2real/pose_runs
Block: how far it is from its place in the hand that holds it (against the reference).  Fingers: largest gap between command and measured angle.  Load: largest reading of the hand SDK; the drives
are limited to 1.5 A and the readings of 2026-12 end at 1.5, so it is taken as amperes."""
import argparse, json
from pathlib import Path
import numpy as np
import pose_core as C

STRETCHES = ((3.7, 4.1), (14., 17.6), (23., 27.5), (28., 29.)); LIMIT = 1.5
FINGERS = [f'{h}{f}{k}' for h in '左右' for f in ('拇指', '食指', '中指', '无名指', '小指') for k in range(1, 5)]
p = argparse.ArgumentParser(); p.add_argument('run', nargs='?'); p.add_argument('--package'); a = p.parse_args(); root = Path.home()/'.local/state/dex-sim2real/pose_runs'
run = Path(a.run) if a.run else sorted(root.iterdir())[-1]; meta = json.loads((run/'meta.json').read_text()); load = lambda k: np.load(run/(k+'.npy'), mmap_mode='r'); info = np.array(load('info'))
rows = np.flatnonzero(info[:, 0] > 0); go = rows[info[rows, 1] == 0]; n = info[go, 0].astype(int); total = meta['policy']['total']; stamps = np.array(load('stamps')); name = f"{meta['policy']['run']}@{meta['policy']['iteration']}"
if not len(go): raise SystemExit(f'{run}: 没有一拍记录')
package = Path(a.package) if a.package else Path(__file__).resolve().parent/'policies'/meta['config']['policy']; b = C.Bundle(package); role = b.d['hand_role'][:, 0]
q, cmd, seen = np.array(load('joints'))[go, 14:], np.array(load('cmd'))[go, 14:], np.array(load('seen'))[go, 0]; amps = np.abs(np.array(load('effort'))[go, 14:]) if (run/'effort.npy').is_file() else np.full(q.shape, np.nan)
i = np.clip(n-1-b.info['start_hold'], 0, b.states-1); w, o = b.d['wrist_ref'][i], b.d['object_ref'][i]; ref = np.stack([C.relative(w[:, h], o) for h in range(2)], 1); mm = 1e3*np.linalg.norm(seen[..., :3]-ref[..., :3], axis=-1); deg = np.degrees(2*np.arccos(np.clip(np.abs((seen[..., 3:]*ref[..., 3:]).sum(-1)), 0, 1)))
print(f"{run.name}  {name}  {n[-1]}/{total} 拍，{(stamps[go[-1], 0]-stamps[go[0], 0])/1e9:.1f} 秒；暂停 {int((info[rows, 1] == 1).sum())} 拍；定位最旧 {info[go, 2].max():.0f} ms；电流 {'有' if np.isfinite(amps).all() else '缺 %.0f%%' % (100*np.isnan(amps).mean())}")
for t0, t1 in ((0., total*.02),)+STRETCHES:
    m = (n*.02 >= t0) & (n*.02 <= t1)
    if not m.any(): print(f'{t0:5.1f}-{t1:4.1f} 秒  没有走到'); continue
    gap = np.degrees(np.abs(cmd-q)[m]); j = np.unravel_index(gap.argmax(), gap.shape)[1]; hold = [h for h in range(2) if role[i[m], h].mean() > .5]; text = f'{t0:5.1f}-{t1:4.1f} 秒  '
    text += '，'.join(f"方块离{'左右'[h]}手中的位置最多 {np.where(role[i[m], h] > .5, mm[m, h], 0).max():.0f} mm、{np.where(role[i[m], h] > .5, deg[m, h], 0).max():.0f}°" for h in hold)+f'；手指离指令最多 {gap.max():.0f}°（{FINGERS[j]}）'
    if np.isfinite(amps[m]).any(): x = np.nan_to_num(amps[m]); k = np.unravel_index(x.argmax(), x.shape)[1]; text += f'；电流最大 {x.max():.2f}（{FINGERS[k]}），{100*(x > .95*LIMIT).any(1).mean():.0f}% 的时间到上限'
    print(text)
