"""Low-priority serial regression only. No CUDA, no optimizer, no DAgger or hardware."""
import torch,time,json
import numpy as np
from offline import weight,here,sc,load_student
from projector import D435
import jobs, pool
def main():
    torch.set_num_threads(1)
    st,_=load_student(weight,device='cpu')
    camera=D435()
    net=sc.teacher()
    slot=pool.Slot()
    hg=None
    results=[]
    tic=time.monotonic()
    for index,job in enumerate(jobs.dev_jobs()):
        pool._reset(slot,dict(job, beta=0.,record=False))
        if hg is None: hg=sc.HandGeoms(slot.env)
        h=None
        for k in range(1100):
            d=pool._payload(slot,net,hg)
            with torch.inference_mode():
                x,g,o,t=[torch.from_numpy(d[name])[None] for name in ['x','geo','obj','goal']]
                cloud=camera(g,o,'L0',template=st.template)['cloud']
                act,h=st(x[:,None],g[:,None],o[:,None],t[:,None],h,cur_override=cloud[:,None])
            reason=pool._step(slot,act[0,0].numpy(),{})
            if reason:break
        if not reason: raise RuntimeError('unexpected horizon')
        row=pool._finish(slot,reason,[])
        print(index,row['group'],row['steps'],row['ok'],reason,round(time.monotonic()-tic,2))
        results.append(row)
    result=dict(mode='CPU serial fp32 L0 development regression',n=len(results),
                complete=sum(r['complete'] for r in results),seconds=time.monotonic()-tic,cases=results)
    (here/'checks/cpu_dev.json').write_text(json.dumps(result,indent=2)+'\n')
    print('done',result['complete'])
if __name__=='__main__':main()
