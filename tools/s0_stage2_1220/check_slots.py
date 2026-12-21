"""Check asynchronous env reuse, sensor replay and policy boundary."""
from observer import *
from projector import D435, ROOT
from offline import weight,load_student
from timing import make_clock
import json
@torch.inference_mode()
def main():
    st,_=load_student(weight,device='cpu')
    z=np.load(ROOT/'checks/nominal.npz')
    g,o,t,x=[torch.from_numpy(z[k]) for k in ('geo','obj','goal','x')]
    camera=D435()
    seeds=[1000,2000]
    clocks=[make_clock(90,seeds[j],p) for j,p in enumerate(['load','busy'])]
    geo=torch.stack([g[208:298],g[440:530]])
    obj=torch.stack([o[208:298],o[440:530]])
    report={}
    for level in LEVELS:
        stream=Slots(camera,st.template,level,seeds,clocks)
        batch=replay_window(camera,st.template,level,geo,obj,[0,0],[0,0],60,seeds,clocks)
        split=replay_window(camera,st.template,level,geo[:,16:60],obj[:,16:60],[36,36],[16,16],24,seeds,clocks)
        d=(split['cloud']-batch['cloud'][:,36:60]).abs().max()
        assert d<1e-6,(level,float(d))
        delta=0.
        for k in range(60):
            for ids in ([[1],[0]] if k%5==0 else [[1,0]]):
                frame=stream.observe(geo[ids,k],obj[ids,k],ids)
                assert frame['keep'].all()
                delta=max(delta,(batch['cloud'][ids,k]-frame['cloud']).abs().max().item())
        assert delta<1e-6,(level,delta)
        stream.reset(0,seeds[1],clocks[1])
        reset=stream.observe(geo[1:2,0],obj[1:2,0],[0])
        torch.testing.assert_close(reset['cloud'],batch['cloud'][1:2,0],rtol=0,atol=1e-6)
        a,h=policy_step(st,x[None,208:214],t[None,208:214],batch['cloud'][:1,:6])
        assert a.shape==(1,6,52) and torch.isfinite(a).all()
        report[level]=dict(max_abs_delta=delta,split_abs=float(d),reset=True,policy=list(a.shape))
        print(level,report[level])
    # If a camera sees nothing, no hidden object or previous episode is injected.
    far=geo[:1,0].clone();far[...,:3]+=10
    miss=camera(far,obj[:1,0]+torch.tensor([10,10,10,0,0,0,0]),'L1b')
    assert not miss['keep'].any() and int(miss['available'][0])==0
    report['empty_returns_zero_valid']=True
    (ROOT/'checks/slots.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
