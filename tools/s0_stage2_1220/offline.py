"""Prepare 944 nominal frames for sensor tests. CPU-only physics, no optimization."""
from pathlib import Path
import sys
import numpy as np
import torch
here = Path(__file__).resolve().parent
sys.path[:0] = [str(here),str(here.parent/'s0_fixed_1219')]
import simcore as sc
from model import load_student
weight=here.parent/'s0_fixed_1219/runs/S1-D_s1000_r8/rounds/r08.student.pt'
@torch.inference_mode()
def nominal():
    net=sc.teacher()
    env=sc.make_env()
    obs=sc.reset(env,0)
    hg=sc.HandGeoms(env)
    state=[]
    for k in range(sc.N_STEPS):
        state.append((hg(env), env._state.object_pose[0].numpy().copy(), sc.goal_pose(env).copy(),
                      net.simulation_input(obs)[0].numpy().copy()[sc.KEEP], int(env.progress.cursor[0])))
        step=env.step(net.simulation_action(obs),auto_reset=False)
        if bool(step.transition.failure[0]):
            raise RuntimeError(('nominal failure', k))
        obs=step.observation
    data={k:np.stack(v) for k,v in zip(('geo','obj','goal','x','cursor'),zip(*state))}
    print({k:v.shape for k,v in data.items()})
    np.savez(here/'checks/nominal.npz', **data)
if __name__ == '__main__':
    nominal()
