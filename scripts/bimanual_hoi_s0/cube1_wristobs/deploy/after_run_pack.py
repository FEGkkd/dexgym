# runs on the training machine (after_run.py --pack sends it there): the flights of one policy in the exam, joined to one file per friction. after_run_pack.py RUN_ITER...
import glob, os, sys, numpy as np
W = '/DATA/dexgym/wristobs/code/artifacts/cube_new1/sim2sim/'; O = '/DATA/dexgym/wristobs/tmp/after/ref/'; os.makedirs(O, exist_ok=True); N = 714
pad = lambda x: np.concatenate([x, np.full((max(N-len(x), 0),)+x.shape[1:], np.nan)])[:N].astype(np.float32)
for c in sys.argv[1:]:
    for k, groups in ((1, ['u_%s_x1_24', 'u_%s_x1_32']), (2, ['e_%s_x2_32', 'e_%s_x2_40']), (3, ['e_%s_x3_32', 'e_%s_x3_40'])):
        d = []; used = []
        for g in groups:
            if not os.path.exists('/DATA/dexgym/wristobs/logs/'+g % c+'.done'): continue      # a test that is still running would be packed half
            f = sorted(glob.glob(W+g % c+'/*/hands.npz')); used += [f'{g % c} ({len(f)})'] if f else []; d += [(np.load(x), np.load(os.path.dirname(x)+'/path.npy')) for x in f]
        if not d: print(f'{c} x{k}: no finished test yet'); continue
        np.savez_compressed(f'{O}{c}_x{k}.npz', hands=np.stack([pad(h['hands']) for h, _ in d]), cube=np.stack([pad(h['cube']) for h, _ in d]), err=np.stack([pad(h['err']) for h, _ in d]), path=np.stack([pad(p) for _, p in d]))
        print(f'{c} x{k}: {len(d)} runs from', ', '.join(used))
