"""Regression tests for the training-only contact-transfer path."""
from types import SimpleNamespace
import math
import torch
from dexgym.tasks.direct.bimanual_hoi_s0.contact_transfer import ContactTransfer
from dexgym.tasks.direct.bimanual_hoi_s0.env import TrackingEnv, EnvConfig
from dexgym.tasks.direct.bimanual_hoi_s0.mdp import graded_penetration_cost
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.v1g_contract import REWARD_CONFIG, TERMINATION_CONFIG
from dexgym.tasks.direct.bimanual_hoi_s0.perception import Perception

def test_static_fraction_no_leak():
    g = torch.Generator().manual_seed(49)
    n = 4096
    frames = torch.arange(n) % 2
    fields = [torch.ones(n, *shape) for shape in [(40,), (40,), (2,7), (2,6), (7,), (6,)]]
    cfg = ContactTransfer()
    out = cfg.reset_fields(fields,frames,g)
    stopped = out[1][:,0] == 0
    assert .70 < stopped[::2].float().mean() < .80 and not stopped[1::2].any()
    for k in [0,2,4]:
        assert (out[k] == 1).all()
    for k in [1,3,5]:
        assert (out[k][stopped] == 0).all() and (out[k][~stopped] == 1).all()
    pose = torch.zeros(n,7)
    pose[:,6]=1.
    env = SimpleNamespace(rng=g, device='cpu', table_support=None)
    p = TrackingEnv._perturbed_object_pose(env,pose,(cfg.start_translation_m,
              math.radians(cfg.start_rotation_deg),cfg.start_noise_probability))
    dist = p[:,:3].norm(dim=-1)
    assert dist.max() <= .001501 and .60 < (dist > 0).float().mean() < .70
    assert p[:,3:6].norm(dim=-1).max() < .004365
    torch.testing.assert_close(p[:,3:].norm(dim=-1),torch.ones(n))

def test_gate_and_gradient():
    w = torch.zeros(4,2,7)
    w[:,:,6]=1.
    w[:,1,0]=.20
    d = torch.full((4,2,21),.006)
    d[1,1]=.02
    cmd = w.clone().requires_grad_()
    r = ContactTransfer().spread(cmd,w,d,torch.tensor([1.,1.,0.,.5]))
    torch.testing.assert_close(w.mean(1),r.mean(1))
    torch.testing.assert_close(r[:,1,0]-r[:,0,0],torch.tensor([.208,.20,.20,.204]))
    assert torch.equal(r[:,:,3:],w[:,:,3:])
    r.square().sum().backward()
    assert cmd.grad.isfinite().all()

def test_reward_and_contact_cost():
    cfg = ContactTransfer()
    a = torch.tensor([[0.,0,0,0,0,2.],[0.,0,0,0,0,-2.]],requires_grad=True)
    y = cfg.spin(a,a[:1].detach())
    assert y[0] > y[1] > 0
    y.sum().backward()
    assert a.grad.isfinite().all() and a.grad[1,-1]>0
    env=SimpleNamespace(perception=Perception(),hand_object_geometry=None,
                        config=EnvConfig(reward=REWARD_CONFIG))
    cfg.activate(env)
    assert not REWARD_CONFIG.penalizes_penetration
    cost = graded_penetration_cost(torch.tensor([.002,.003,.005]),TERMINATION_CONFIG,env.config.reward)
    torch.testing.assert_close(cost,torch.tensor([0.,.03,.15]))

def test_combined_spinning_and_recovery():
    from dataclasses import asdict
    from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_training import _trained_reward
    pose = torch.tensor([[0., 0., 0., 0., 0., 0., 1.]])
    twist = torch.tensor([[0.,0,0,0,0,2.]])
    cfg = ContactTransfer()
    env = SimpleNamespace(perception=Perception(),hand_object_geometry=None,position_precision=None,rotation_precision=None,config=EnvConfig(reward=REWARD_CONFIG),
            ref={'object_twist_ref':twist,'object_pose_ref':pose}, abd_penalty=None,
            rotation_recovery=(.2, math.pi/4), object_smoothness=None, inhand_smoothness=None,
            _contact_guidance=lambda *args:(torch.tensor([False]), torch.tensor([.09])))
    cfg.activate(env)
    assert asdict(env.config.reward) == _trained_reward(dict(
        reward=asdict(REWARD_CONFIG),cube1_contact_transfer=asdict(cfg)))
    phase, total=TrackingEnv.contact_guidance(env,
        SimpleNamespace(object_pose=pose,object_twist=twist),torch.tensor([0]))
    torch.testing.assert_close(total, torch.tensor([.37]))
    assert not phase.item()

