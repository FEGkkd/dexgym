"""R3 deployment boundary. No camera generator, physics state, teacher or ROS transport."""
from pathlib import Path
import hashlib,sys
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'s0_fixed_1219'))
from model import load_student
SHA='641d876b479396939d8f6cc70d43c6414572ad4a329473866465ebef2e066b06'
def features(fq,fd,wr,tw,landmarks,g,history,gravity):
    from dexgym.tasks.direct.bimanual_hoi_s0 import mdp
    # All points in this function are robot FK or pre-computed hand references.
    rel=mdp._relative(wr[:,0],wr[:,1])
    gr=mdp._relative(g.wrist_pose[:,0],g.wrist_pose[:,1])
    gp=mdp._local_points(g.wrist_pose,g.hand_points)
    cur=mdp._local_points(wr,landmarks)
    past=history.previous_command
    return mdp._vectors(fq,fd,mdp._pose6(wr),tw,mdp._pose6(rel),
        g.finger_q,mdp._pose6(g.wrist_pose),gp,mdp._pose6(gr),
        g.finger_q-fq,g.wrist_pose[...,:3]-wr[...,:3],
        mdp.orientation_error(wr[...,3:],g.wrist_pose[...,3:]),gp-cur,
        past.finger_q,mdp._pose6(past.wrist_pose),history.previous_wrist_twist,
        history.previous_action,history.previous_action-history.previous_previous_action,
        gravity.reshape(1,3))
class Deploy:
    def __init__(self,path):
        if hashlib.sha256(path.read_bytes()).hexdigest()!=SHA:raise ValueError('R3 fingerprint')
        self.net,ck=load_student(path,device='cpu')
        assert ck['arch']=='D' and ck['round']==3 and ck['level']=='L4'
        self.net.eval().requires_grad_(False)
        self.h=None
    @torch.inference_mode()
    def step(self,x,target,cloud):
        assert x.shape==(1,667) and target.shape==(1,7) and cloud.shape==(1024,6)
        assert np.isfinite(cloud).all() and torch.isfinite(x).all() and torch.isfinite(target).all()
        a,self.h=self.net(x[:,None],None,None,target[:,None],self.h,
                    cur_override=torch.from_numpy(cloud[None,None]),aug=False)
        assert a.shape==(1,1,52) and torch.isfinite(a).all() and a.abs().max()<=1.000001
        return a[:,0]
