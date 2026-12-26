"""Paired Native/Warp RSI qualification of the random command-sequence pool, split over worker processes.

Probes every second frame and every segment start (segment ends have no remaining interval in their own
sequence). Writes <root>/pool/{reference_audit,rsi_qualification}.json in the format open_cube1_scene reads.
Usage: host.sh qualify_pool.py ROOT [--native-workers 16] [--warp-workers 8]
"""
from pathlib import Path
import sys, json, time, argparse
import multiprocessing as mp
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pilot
from run_stage1 import L
from dexgym.tasks.direct.bimanual_hoi_s0.assets import load_object_asset
from dexgym.tasks.direct.bimanual_hoi_s0.reference.rsi import qualify_rsi

_REF = {}


def _work(job):
    backend, frames = job
    import torch
    torch.set_num_threads(1)
    asset = load_object_asset('cube1')
    if backend == 'native':
        from dexgym.tasks.direct.bimanual_hoi_s0.physics.native import NativePhysics as Physics
    else:
        from dexgym.tasks.direct.bimanual_hoi_s0.physics.warp import WarpPhysics as Physics
    result = qualify_rsi(_REF['ref'], Physics(asset.load_model()), frames=frames)
    keep = set(frames)
    return [dict(index=row['index'], eligible=row['eligible'], reasons=row['reasons'])
            for row in result.rows if row['index'] in keep]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    p.add_argument('--native-workers', type=int, default=16)
    p.add_argument('--warp-workers', type=int, default=8)
    args = p.parse_args()
    out = args.root / 'pool'
    out.mkdir(parents=True, exist_ok=True)
    asset = load_object_asset('cube1')
    pilot.profile = 'pool'
    ref, audit = pilot.checked(L, asset.load_model(), pilot.CLIP, [4, 809])
    (out / 'reference_audit.json').write_text(json.dumps(audit, indent=1))
    _REF['ref'] = ref
    ends = np.asarray(ref.segment_end)
    starts = np.asarray(audit['segment_starts'])
    index = np.arange(ref.num_states)
    probe = np.union1d(index[(index % 2 == 0) & (index < ends)], starts)
    print('frames', ref.num_states, 'probed', len(probe), flush=True)
    ctx = mp.get_context('fork')
    reports = {}
    began = time.time()
    pools = {name: ctx.Pool(n) for name, n in (('native', args.native_workers), ('warp', args.warp_workers))}
    pending = {}
    for name, pool in pools.items():
        chunks = np.array_split(probe, 4 * (args.native_workers if name == 'native' else args.warp_workers))
        pending[name] = pool.map_async(_work, [(name, [int(f) for f in c]) for c in chunks if len(c)])
    for name, result in pending.items():
        rows = sorted((row for chunk in result.get() for row in chunk), key=lambda r: r['index'])
        eligible = [r['index'] for r in rows if r['eligible']]
        reports[name] = dict(status='PASS' if 0 in eligible else 'FAIL', backend=name,
                             reference_sha256=ref.sha256, total_frames=ref.num_states,
                             probed_frames=len(rows), physically_qualified_starts=len(eligible),
                             start_frame_zero_qualified=0 in eligible, rows=rows)
        print(name, 'RSI', len(eligible), '/', len(rows), 'probed', round(time.time() - began), 's', flush=True)
    for pool in pools.values():
        pool.close()
    both = {r['index'] for r in reports['native']['rows'] if r['eligible']} & {
        r['index'] for r in reports['warp']['rows'] if r['eligible']}
    missing = sorted(set(starts.tolist()) - both)
    print('paired', len(both), 'segment starts not qualified', missing, flush=True)
    (out / 'rsi_qualification.json').write_text(json.dumps(reports) + '\n')


if __name__ == '__main__':
    main()
