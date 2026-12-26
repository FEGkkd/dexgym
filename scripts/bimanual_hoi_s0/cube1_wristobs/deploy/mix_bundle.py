"""Several policies of one trajectory in one bundle: mix_bundle.py OUT.npz LABEL A.npz [B.npz ...] SPEC

SPEC is a list of [first control, weights...]; between two entries the weights go over linearly within RAMP controls (default 10), e.g. "[[0,1,0],[290,0,1]]": A until 5.8 s, then B;
"[[0,0.5,0.5]]": the mean of both actions. All bundles must share reference, limits and action scales; only the networks differ. LABEL is the run name shown on the console, e.g. new1_h1."""
import json, sys
import numpy as np

RAMP = 10


def main(out, label, *rest):
    files, spec = rest[:-1], json.loads(rest[-1]); Z = [dict(np.load(f, allow_pickle=False)) for f in files]; I = [json.loads(str(z['info'])) for z in Z]; net = lambda k: k[0] in 'wb' and k[1:].isdigit() or k in ('norm_mean', 'norm_std')
    for z, i in zip(Z[1:], I[1:]):
        for k in Z[0]:
            if k != 'info' and not net(k): assert np.array_equal(z[k], Z[0][k]), k
        assert {k: v for k, v in i.items() if k not in ('run', 'iteration', 'actor', 'actor_sha256')} == {k: v for k, v in I[0].items() if k not in ('run', 'iteration', 'actor', 'actor_sha256')}, 'action or timing differ'
    total = int(I[0]['total']); mix = np.zeros((total, len(Z)), np.float32); mix[:] = spec[0][1:]
    for (_, *a), (t, *b) in zip(spec, spec[1:]):
        w = np.clip((np.arange(total)-t+1)/RAMP, 0, 1)[:, None]; on = np.arange(total) >= t; mix[on] = ((1-w)*np.array(a)+w*np.array(b))[on]
    assert np.allclose(mix.sum(1), 1) and (mix >= 0).all()
    d = dict(Z[0]); d.update({f'n{n}_{k}': z[k] for n, z in enumerate(Z) if n for k in z if net(k)}); d['mix'] = mix
    info = dict(I[0]); info.update(run=label, mix=[[i['run'], i['iteration']] for i in I], spec=spec); d['info'] = np.array(json.dumps(info)); np.savez(out, **d); print(out, info['run'], info['iteration'], info['mix'], spec)


if __name__ == '__main__': main(*sys.argv[1:])
