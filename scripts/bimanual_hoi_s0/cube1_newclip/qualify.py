"""Paired Native/Warp RSI qualification of one held-out Cube1 clip, split over worker processes.

Same report format as cube1_online.prepare (read by open_cube1_scene), but every frame is probed in parallel.
Usage (env.sh sourced, via host.sh): qualify.py --library L --clip C --output DIR [--native-workers 20] [--warp-workers 6]
"""
from pathlib import Path
import argparse, json, time
import multiprocessing as mp
import numpy as np
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.cube1_online import open_reference
from dexgym.tasks.direct.bimanual_hoi_s0.reference.rsi import qualify_rsi

_REF = {}


def _work(job):
    backend, frames = job
    import torch
    torch.set_num_threads(1)
    if backend == 'native':
        from dexgym.tasks.direct.bimanual_hoi_s0.physics.native import NativePhysics as Physics
    else:
        from dexgym.tasks.direct.bimanual_hoi_s0.physics.warp import WarpPhysics as Physics
    result = qualify_rsi(_REF['ref'], Physics(_REF['asset'].load_model()), frames=frames)
    keep = set(frames)
    return [dict(index=row['index'], eligible=row['eligible'], reasons=row['reasons'])
            for row in result.rows if row['index'] in keep]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--library', type=Path, required=True)
    p.add_argument('--clip', required=True)
    p.add_argument('--window', type=int, nargs=2)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--native-workers', type=int, default=20)
    p.add_argument('--warp-workers', type=int, default=6)
    p.add_argument('--backend', choices=('native', 'warp'), help='probe one backend now; the report is written once both are there')
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    asset, _, ref, audit = open_reference(args.library, args.clip, args.window)
    (args.output / 'reference_audit.json').write_text(json.dumps(audit, indent=1, default=str))
    _REF.update(ref=ref, asset=asset)
    probe = np.arange(ref.control_intervals)
    print(args.clip, 'states', ref.num_states, 'probed', len(probe), flush=True)
    ctx = mp.get_context('fork')
    began, reports, pending, pools = time.time(), {}, {}, {}
    for name, n in (('native', args.native_workers), ('warp', args.warp_workers)):
        if args.backend not in (None, name):
            continue
        pools[name] = ctx.Pool(n)
        chunks = [c for c in np.array_split(probe, 4 * n) if len(c)]
        pending[name] = pools[name].map_async(_work, [(name, [int(f) for f in c]) for c in chunks])
    for name, result in pending.items():
        rows = sorted((row for chunk in result.get() for row in chunk), key=lambda r: r['index'])
        rows.append(dict(index=ref.control_intervals, eligible=False, reasons=['no_remaining_control_interval']))
        eligible = [r['index'] for r in rows if r['eligible']]
        reports[name] = dict(status='PASS' if 0 in eligible else 'FAIL', backend=name,
                             reference_sha256=ref.sha256, total_frames=ref.num_states,
                             probed_frames=len(rows), physically_qualified_starts=len(eligible),
                             start_frame_zero_qualified=0 in eligible, rows=rows)
        print(name, 'RSI', len(eligible), '/', len(rows), round(time.time() - began), 's', flush=True)
    for pool in pools.values():
        pool.close()
    if args.backend:
        (args.output / f'{args.backend}.json').write_text(json.dumps(reports[args.backend]))
        for name in ('native', 'warp'):
            if not (args.output / f'{name}.json').exists():
                return
            reports[name] = json.loads((args.output / f'{name}.json').read_text())
            assert reports[name]['reference_sha256'] == ref.sha256, f'{name}.json belongs to another reference'
        reports = {name: reports[name] for name in ('native', 'warp')}
    both = {r['index'] for r in reports['native']['rows'] if r['eligible']} & {
        r['index'] for r in reports['warp']['rows'] if r['eligible']}
    print('paired', len(both), 'of', ref.control_intervals, 'frame0', 0 in both, flush=True)
    (args.output / 'rsi_qualification.json').write_text(json.dumps(reports) + '\n')


if __name__ == '__main__':
    main()
