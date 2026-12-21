"""Read-only summary of L4 diagnostics for the project runbook."""
from pathlib import Path
import csv
import hashlib
import json
import platform
import datetime

root=Path(__file__).resolve().parent
logs=root/'logs'

def read(n):
    p=logs/n
    return p.read_text(errors='replace').splitlines() if p.is_file() else []

def snapshot(name,gpu):
    lines=read(name+'.log')
    results=[]
    for line in lines:
        if line.startswith('{'):
            try:results.append(json.loads(line))
            except json.JSONDecodeError:pass
    stats=[]
    for row in csv.reader(read(gpu+'.gpu.csv')):
        try:stats.append(tuple(float(v) for v in row[-3:]))
        except ValueError:pass
    result=dict(pass_marker=any(line.startswith('PASS ') for line in lines),measurements=results)
    if stats:
        result.update(samples=len(stats),used_peak_MiB=max(s[0] for s in stats),free_min_MiB=min(s[1] for s in stats),
                      utilization_peak=max(s[2] for s in stats))
    if not result['pass_marker']: result['tail']=lines[-8:]
    return result


def main():
    tests={'cuda':'cuda_default','smoke':'smoke_default','match':'match_default',
           'warmcheck':'warmcheck_default','chunks':'chunks_default','replay':'replay_--verify','b32':'backward_32','b416':'backward_416',
           'probe32':'probe_32','probe416':'probe_416','cost416':'cost_416',
           'pair360':'pair_360','pair1536':'pair_1536'}
    data=dict(time_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        python=platform.python_version(),ball=json.loads(read('ball.log')[-1]),grouping=json.loads(read('group.log')[-1]),
        pair1536_note="Use clean repeat only. Prior duplicate output and sampler were archived in logs/first1536/.",
        warp_init=read("warp_copy.log")[-2:],packages=read('frozen.txt'),
        bundle=next(root.glob('s0_l4_*.tar.gz.sha256')).read_text().strip(),
        environment=read('env.log')[-4:],jobs=read('suite.log'),
        tools={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [*root.glob('l4_*.py'),*root.glob("warp_*.py"),*root.glob('cloud*.*')] if p.suffix in ('.sh','.py')},
        results={name:snapshot(name,gpu) for name,gpu in tests.items() if (logs/(name+'.log')).exists()})
    for name,item in data['results'].items():
        print(name,'PASS' if item['pass_marker'] else 'pending/failed',item.get('used_peak_MiB'),flush=True)
    (root/'L4_CLOUD_RESULTS.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


if __name__=='__main__': main()
