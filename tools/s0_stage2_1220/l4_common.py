"""One immutable D435 clock per segment, including its recorded warm prefix."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from timing import make_clock, PROFILES

HERE = Path(__file__).resolve().parent
S1 = HERE.parent / "s0_fixed_1219"
R8 = S1 / "runs/S1-D_s1000_r8/rounds/r08.student.pt"
R8_SHA = "eabc9442072a67244603689e1c1e14cda6fad04b7fb7399c5250160fd3bd505a"
GT_SHA = "cad0a2c4f08903ca96338286c415de5839c72e3bdfb7e54fdf8cd03e182b9764"
HISTORY = 20
FRICTION = .22

def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1<<20), b""):
            h.update(chunk)
    return h.hexdigest()

def validate_files():
    import simcore as sc
    if (sc.TEACHER.name != 'checkpoint_53000.actor.pt' or sc.TEACHER.parent.name!='gt16'
        or sc.TEACHER_SHA != GT_SHA or sha(sc.TEACHER)!=GT_SHA or sha(R8)!=R8_SHA):
        raise ValueError("wrong weights: require S1-D s1000 R8 and gt16@53000")
    if (os.environ.get('GT_SUITE_FRICTION')!='0.22' or os.environ.get('SIM2SIM_HAND_FRICTION')!='0.22'
        or sc.START_HOLD!=10 or len(sc.KEEP)!=667):
        raise ValueError("wrong environment, use run_l4.sh")
    return sc

def load_r8(device):
    import torch
    from model import load_student
    validate_files()
    st, ck = load_student(R8, device=device)
    if ck.get('arch')!='D' or ck.get('round')!=8 or ck.get('teacher_sha256')!=GT_SHA:
        raise ValueError("unexpected R8 metadata")
    if not (st.mean.numel()==st.std.numel()==667 and torch.isfinite(st.mean).all()
            and torch.isfinite(st.std).all() and (st.std>0).all()):
        raise ValueError("invalid R8 normalization")
    return st,ck

def sensor_seed(job):
    return int(job['camera']['seed'])

def clock_for(job):
    c=job['camera']
    if (c['profile'] not in PROFILES or c['history']!=HISTORY or not 0<=c['warm']<c['steps']
        or job['domain'][0]!=1.0):
        raise ValueError("invalid camera job or non-unit contact multiplier")
    clk=make_clock(c['steps'],seed=sensor_seed(job),profile=c['profile'],
                   start_ms=c['start_ms'],history=HISTORY)
    if clk.overrun.any() or clk.repeat[0]:
        raise ValueError("clock fails history bound or starts with a stale packet")
    return clk

def attach(job, profile, seed):
    job=dict(job)
    domain=list(job.get('domain') or [1.]*4)
    domain[0]=1.
    job['domain']=domain
    snap=job.get('snapdata')
    warm=len(snap[1]) if snap is not None else 0
    if 'snapref' in job and snap is None: raise ValueError("attach camera after resolving snapshots")
    if 'warm_k' in job: job['warm_k']=warm
    horizon=int(job.get('max_steps',944+job.get('hold',0)-job.get('frame',0)))+warm
    c=make_clock(horizon,seed=seed,profile=profile,history=HISTORY)
    if c.overrun.any():raise ValueError("not enough history for this camera trace")
    job['camera']=dict(profile=profile,seed=int(seed),start_ms=float(c.start_ms),
                       steps=horizon,warm=warm,history=HISTORY)
    return job

def mix(jobs, seed, round_id, stream=0):
    """Permute a balanced list across jobs, independent of physical RNG, sorting and worker assignment."""
    if len(set(j['id'] for j in jobs))!=len(jobs):raise ValueError("duplicate job id")
    rng=np.random.default_rng(np.random.SeedSequence([seed,round_id,stream,435]))
    # Shuffle inside blocks to balance job types even when the longest segments are first.
    profiles=[str(p) for _ in range((len(jobs)+2)//3) for p in rng.permutation(PROFILES)]
    return [attach(j,p,int(rng.integers(1,2**31))) for j,p in zip(jobs,profiles)]

def plain(jobs):
    return [{k:v for k,v in j.items() if k!='snapdata'} for j in jobs]

def camera_fingerprint():
    from timing import DEFAULT_ROOT
    cfg=DEFAULT_ROOT/'d435.json'
    paths=[HERE/'checks/surfaces.npz',cfg]+[DEFAULT_ROOT/p for p in json.loads(cfg.read_text())['traces'].values()]
    return {str(p.relative_to(HERE.parent)):sha(p) for p in paths}
