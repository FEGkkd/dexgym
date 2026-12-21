"""Single-factor follow-ups for the frozen R8 nominal. Run separately, never in training."""
import argparse, os, json, dataclasses
import numpy as np
import torch
import zero_sensor as z
from timing import make_clock,DT
from summarize_sensor import rollup

class NoHoles(z.DiagnosticCamera):
    def _noise(self,depth,mask,key):
        depth,keep,edge=super()._noise(depth,mask,key)
        return depth,torch.ones_like(keep),edge

def instant(steps,seed,profile):
    # At the first control step with each distinct received packet, capture
    # both sensors at the current control time instead of looking backwards.
    # Keep frame identity, noise refresh and stale-frame holds unchanged.
    c=make_clock(steps,seed,profile)
    t=np.maximum.accumulate(np.where(c.repeat,0.,np.arange(steps)*DT))
    return dataclasses.replace(c,depth_ms=t,rgb_ms=t,arrival_ms=t,
                               cold=np.zeros_like(c.cold),overrun=np.zeros_like(c.overrun))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--controls',nargs='+',choices=['depth_only','instant_normal','instant_busy','instant_load'],required=True)
    parser.add_argument('--share',type=float,default=.60)
    args=parser.parse_args()
    assert 0<args.share<=1 and os.environ['CUDA_VISIBLE_DEVICES']=='' and os.getpriority(os.PRIO_PROCESS,0)==19
    assert os.sched_getscheduler(0)==os.SCHED_IDLE
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    np.random.seed(1000);torch.manual_seed(1000)
    assert z.digest(z.weight.read_bytes())==z.SHA
    st,_=z.load_student(z.weight,device='cpu')
    st.requires_grad_(False).eval()
    net=z.sc.teacher();slot=z.pool.Slot()
    job=z.jobs.dev_jobs()[0]
    out=z.BASE/'diagnostics'
    out.mkdir(parents=True,exist_ok=True)
    ref=json.loads((z.PREV/'dev_00.json').read_text())
    for tag in args.controls:
        if tag=='depth_only':
            level='L3'
            cam=NoHoles().eval()
            z.make_clock=make_clock
        else:
            level=tag.replace('instant_','L4_')
            cam=z.DiagnosticCamera().eval()
            z.make_clock=instant
        original=json.loads((z.BASE/level/'nominal_0.json').read_text())
        rollup(original,ref,level)
        sources=dict(original['sources'])
        sources['diagnose_sensor.py']=z.digest((z.here/'diagnose_sensor.py').read_bytes())
        dest=out/f'{tag}.json'
        if dest.exists():
            r=json.loads(dest.read_text())
            assert r['control']==tag and r['sources']==sources and r['seed']==1000
        else:
            r=z.episode(st,net,cam,slot,job,level,1000,args.share,ref,sources)
            r['control']=tag
        summary=rollup(r,ref,level)
        if level=='L3':
            assert sum(r['edge_holes'])+sum(r['interior_holes'])==0
        else:
            n=min(original['steps'],r['steps'])
            for key in ('frames','repeat'):assert original[key][:n]==r[key][:n]
            assert all(x==0 for x,b in zip(r['age_depth_ms'],r['repeat']) if not b)
        z.write(dest,r)
        z.write(out/f'{tag}_summary.json',summary)
        print('diagnostic',tag,r['steps'],r['ok'],r['reason'],r['final_ok'],flush=True)
if __name__=='__main__':main()
