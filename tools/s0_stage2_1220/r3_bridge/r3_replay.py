"""Replay logged sensor and joint inputs through the same isolated model and display."""
import json, sys, time
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from r3_io import Display, SHA
from r3_core import Core, LAB

def main():
    src=LAB/'field_1000'
    c=Core()
    with np.load(src/'motion.npz') as f:
        arm=f['q'][:-1,c.arm_qpos]
        hand=f['q'][:-1,c.hand_qpos]
        d=f['depth'];r=f['color']
    with np.load(src/'camera.npz') as f:
        pc=f['pc'];k=f['idx']
    assert len(arm)==len(hand)==len(d)==len(r)==944
    assert len(pc)==len(k) and k[0]==0 and np.all(np.diff(k)>0)
    slots=np.searchsorted(k,np.arange(c.total),side='right')-1
    bad_time=(np.arange(c.total)*20-d>200)|(np.arange(c.total)*20-r>250)|(np.abs(d-r)>100)
    for _ in range(16):
        tmp=c.step(arm[0],hand[0],pc[0])
        c.tcp_targets(tmp['cmd'][:14].reshape(2,7))
    c.reset()
    ms=[];actions=[];out=[];overruns=0;finish=[]
    view=Display()
    try:
        start=time.monotonic()+.02
        for i,p in enumerate(slots):
            due=start+i*.02
            delay=due-time.monotonic()
            if delay>0:time.sleep(delay)
            begin=time.monotonic()
            pts=pc[p]
            row=c.step(arm[i],hand[i],pts)
            c.tcp_targets(row['cmd'][:14].reshape(2,7))
            ms.append((time.monotonic()-begin)*1000)
            actions.append(row['action']);out.append(row['cmd'])
            cam=dict(points=len(pts),hz=len(k)/18.88,depth_age_ms=i*20-d[i],rgb_age_ms=i*20-r[i],
                     brightness=float(np.median(pts[:,3:]@[.299,.587,.114])*255))
            status='输入回放 · '+c.backend+' · 不发送动作'
            if bad_time[i]:status+=' · 本拍历史帧时间不满足现场要求'
            overruns+=int(time.monotonic()>due+.02)
            info=dict(online=True,output_enabled=False,mode='replay',status=status,
                      blocked=[],calibration=dict(id='Sim2Sim · 固定工位',accepted=None),camera=cam,
                      joints=dict(arm_count=14,hand_count=40,max_age_ms=None),
                      policy=dict(backend=c.backend,device=c.device,net_ms=c.net_ms,sha=SHA,step=i+1,total=c.total,inference_ms=ms[-1],cmd_count=0,overruns=overruns))
            view.put(info,pts)
            finish.append((time.monotonic()-due)*1000)
        with np.load(src/'commands.npz') as f:
            delta={key:float(np.max(np.abs(np.array(actual)-f[key]))) for key,actual in
                   [('action',actions),('cmd',out)]}
        print(json.dumps(dict(steps=len(ms),backend=c.backend,device=c.device,
              step_p50_p95_ms=np.percentile(ms,[50,95]).tolist(),
              finish_p50_p95_p99_max_ms=np.percentile(finish,[50,95,99,100]).tolist(),
              missed_deadlines=int((np.array(finish)>20).sum()),historical_bad_timing=int(bad_time.sum()),
              max_abs=delta,commands_equal=delta['cmd']==0,hardware_commands=0)))
        if not all(np.isfinite(v) and v <= (0 if c.backend=='cpu' else 1e-5) for v in delta.values()):
            raise AssertionError('Replay action or command mismatch')
    finally:
        view.close()
if __name__=='__main__':main()
