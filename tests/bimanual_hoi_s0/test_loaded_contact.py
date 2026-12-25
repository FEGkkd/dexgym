"""The loaded-contact bonus pays for a finger that presses, not for one that only stands at the surface."""

from types import SimpleNamespace

import torch

from dexgym.tasks.direct.bimanual_hoi_s0.loaded_contact import LoadedContactBonus


class Slab:
    """Surface z = 0; every landmark of finger f sits at height q[4 f] (metres), 8 mm inside the finger."""

    def landmarks(self, q, wrist_pose):
        z = q.unflatten(-1, (2, 5, 4))[..., :1].expand(*q.shape[:-1], 2, 5, 4).flatten(-2)
        z = torch.cat((torch.ones_like(z[..., :1]), z), -1)
        return torch.stack((torch.zeros_like(z), torch.zeros_like(z), z), -1)

    def landmark_distances(self, points, object_pose):
        return points[..., 2]


def make(depth=4.):
    slab = Slab()
    q = torch.full((3, 40), .05)
    q[:, 0:8] = .008  # the reference touches with the first two fingers of the left hand
    reference = dict(hand_points_ref=slab.landmarks(q, None), object_pose_ref=torch.zeros(3, 7))
    return slab, LoadedContactBonus(slab, reference, .2, depth)


def value(slab, bonus, q, command, zero=None):
    state = SimpleNamespace(hand_points=slab.landmarks(q, None), wrist_pose=torch.zeros(1, 2, 7), object_pose=torch.zeros(1, 7))
    return float(bonus(state, command, torch.tensor([1]), zero))


def test_pays_for_pressing_only():
    slab, bonus = make()
    touch = torch.full((1, 40), .05)
    touch[:, 0:8] = .006
    press = touch.clone()
    press[:, 0:8] -= .004
    assert value(slab, bonus, touch, touch) == 0.  # at the surface, no load
    full = value(slab, bonus, touch, press)
    assert .08 < full <= .1  # one of two hands is asked; the other one has nothing to do and earns nothing
    deeper = press.clone()
    deeper[:, 0:8] -= .02
    assert abs(value(slab, bonus, touch, deeper) - full) < 1e-6  # no reward for squeezing harder than asked
    far = touch.clone()
    far[:, 0:8] = .03
    assert value(slab, bonus, far, press) < 1e-3  # a command inside the object does not count before the finger is there


def test_zero_error_and_gradient():
    slab, bonus = make()
    touch = torch.full((1, 40), .05)
    touch[:, 0:8] = .006
    zero = torch.full((1, 40), .001)
    a = value(slab, bonus, touch, touch - zero, zero)
    assert abs(a) < 1e-6  # true = read + zero: a command equal to the reading is no load
    command = (touch - .002).requires_grad_()
    state = SimpleNamespace(hand_points=slab.landmarks(touch, None), wrist_pose=torch.zeros(1, 2, 7), object_pose=torch.zeros(1, 7))
    bonus(state, command, torch.tensor([1])).sum().backward()
    assert torch.isfinite(command.grad).all() and (command.grad[:, 0] < 0).all()  # pushing further in pays


def test_off_by_default(monkeypatch):
    from dexgym.tasks.direct.bimanual_hoi_s0.loaded_contact import loaded_contact_bonus

    monkeypatch.delenv("DEXGYM_LOADED_CONTACT", raising=False)
    assert loaded_contact_bonus(None, None) is None
