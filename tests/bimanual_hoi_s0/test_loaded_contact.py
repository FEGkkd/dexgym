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


def make(depth=4., fingers=3.):
    slab = Slab()
    q = torch.full((3, 40), .05)
    q[:, 0:8] = .008  # the reference touches with the first two fingers of the left hand
    reference = dict(hand_points_ref=slab.landmarks(q, None), object_pose_ref=torch.zeros(3, 7))
    return slab, LoadedContactBonus(slab, reference, .2, depth, fingers)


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


def test_any_finger_counts():
    slab, bonus = make()
    first, other = torch.full((1, 40), .05), torch.full((1, 40), .05)
    first[:, 0:8] = .006
    other[:, 12:20] = .006  # the ring and the little finger instead of the two that touch in the reference
    a, b = value(slab, bonus, first, first - .004), value(slab, bonus, other, other - .004)
    assert a > .08 and abs(a - b) < 1e-6
    more = torch.full((1, 40), .006)
    assert abs(value(slab, bonus, more, more - .004) - .1) < 1e-6  # not more than asked; the free right hand earns nothing
    one = torch.full((1, 40), .05)
    one[:, 0:4] = .006
    assert abs(value(slab, bonus, one, one - .004) - a / 2) < 1e-3


def test_finger_room(monkeypatch):
    from dexgym.tasks.direct.bimanual_hoi_s0 import mdp

    raw = torch.linspace(-3., 3., 104).reshape(2, 52)
    assert torch.equal(mdp.bound_action(raw), raw.clamp(-1., 1.)) or mdp.FINGER_ROOM != 1.
    monkeypatch.setattr(mdp, "FINGER_ROOM", 2.)
    out, bend = mdp.bound_action(raw), torch.arange(40) % 4 != 1
    assert torch.equal(out[:, :40][:, bend], raw[:, :40][:, bend].clamp(-2., 2.))
    assert torch.equal(out[:, :40][:, ~bend], raw[:, :40][:, ~bend].clamp(-1., 1.)) and torch.equal(out[:, 40:], raw[:, 40:].clamp(-1., 1.))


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


class Box:
    """A 50 x 50 x 100 mm block at the origin; every landmark of finger f sits at the point q[4 f : 4 f + 3] (metres)."""

    box_half_size, box_center = torch.tensor([.025, .025, .05]), torch.zeros(3)

    def landmarks(self, q, wrist_pose):
        p = q.unflatten(-1, (2, 5, 4))[..., None, :3].expand(*q.shape[:-1], 2, 5, 4, 3).flatten(-3, -2)
        return torch.cat((torch.ones_like(p[..., :1, :]), p), -2)

    def landmark_distances(self, points, object_pose):
        from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.geometry import box_signed_distance, quat_to_matrix

        local = ((points - object_pose[..., None, None, :3]).unsqueeze(-2) @ quat_to_matrix(object_pose[..., 3:])[..., None, None, :, :]).squeeze(-2)
        return box_signed_distance(local, self.box_center, self.box_half_size)


def test_edge_counts_less_than_face():
    box, pose = Box(), torch.tensor([[.1, -.2, .3, .5, .5, .5, .5]])  # turned block: x -> y -> z -> x
    from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.geometry import quat_to_matrix

    def finger(*local):
        world = quat_to_matrix(pose[:, 3:])[0] @ torch.tensor(local) + pose[0, :3]
        q = torch.full((1, 40), 1.)
        q[:, 0:3] = world
        return q

    q = finger(.033, .0, .0)
    reference = dict(hand_points_ref=box.landmarks(q, None), object_pose_ref=pose)
    plain, faced = LoadedContactBonus(box, reference, .2, 4., 1.), LoadedContactBonus(box, reference, .2, 4., 1., 10., 8.)

    def pay(bonus, at, to):
        state = SimpleNamespace(hand_points=box.landmarks(finger(*at), None), wrist_pose=torch.zeros(1, 2, 7), object_pose=pose)
        return float(bonus(state, finger(*to), torch.tensor([0])))

    middle, near, over = ((.033, y, .0) for y in (.0, .021, .027))
    press = lambda at: (at[0] - .006, *at[1:])
    assert abs(float(faced.way_to_edge(box.landmarks(finger(*near), None), pose)[0, 0, 0]) - .004) < 1e-5
    assert abs(pay(faced, middle, press(middle)) - pay(plain, middle, press(middle))) < 1e-6  # on the face: as before
    assert abs(pay(faced, near, press(near)) / pay(plain, near, press(near)) - .5) < 1e-2  # 4 of 8 mm from the edge: half
    assert pay(faced, over, press(over)) == 0. < pay(plain, near, press(near))  # past the edge: nothing
    long_side = (.0, .033, .046)
    assert abs(float(faced.way_to_edge(box.landmarks(finger(*long_side), None), pose)[0, 0, 0]) - .004) < 1e-5


def test_edge_needs_a_box():
    import pytest

    slab, _ = make()
    q = torch.full((3, 40), .008)
    with pytest.raises(ValueError):
        LoadedContactBonus(slab, dict(hand_points_ref=slab.landmarks(q, None), object_pose_ref=torch.zeros(3, 7)), .2, 4., 3., 10., 8.)
