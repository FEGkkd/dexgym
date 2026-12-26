"""save_rec.py RUN [OUT]: copy the localizer's camera files that cover one robot run (1 s before the start to 3 s after the last control).
The localizer keeps only about the last 15 minutes, so call this right after a run. Reads its folder, writes only OUT/RUN/."""
import json, shutil, sys
from pathlib import Path
run = Path.home()/'.local/state/dex-sim2real/pose_runs'/sys.argv[1]
src = Path.home()/'hoi_ws/hoi_mocap/outputs/metric6d_eval_20261223/runs/rec'
out = Path(sys.argv[2] if len(sys.argv) > 2 else Path.home()/'dexgym/artifacts/robot_video_20261225/rec')/run.name
t0 = json.loads((run/'meta.json').read_text())['t0']/1e9
files = sorted(src.glob('*.pkl'), key=lambda f: int(f.stem)); start = [int(f.stem)/1e9 for f in files]
keep = [f for f, a, b in zip(files, start, start[1:]+[float('inf')]) if b > t0-1 and a < t0+17.5]
if not keep or start[0] > t0: sys.exit(f'{run.name}: the start of the run is no longer in the ring (oldest file is {start[0]-t0:.0f} s after it)' if start else 'no files')
free = shutil.disk_usage(Path.home()).free
if free < 10e9: sys.exit(f'only {free/1e9:.0f} GB free, nothing copied')
out.mkdir(parents=True, exist_ok=True)
for f in keep: shutil.copy2(f, out/f.name)
print(run.name, 'saved', len(keep), 'files,', round(sum(f.stat().st_size for f in keep)/1e6), 'MB in', out)
