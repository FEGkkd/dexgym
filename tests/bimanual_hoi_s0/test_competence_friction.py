"""Friction starts easy and reaches the training range phase by phase, only where the phase is learned."""
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import torch

from dexgym.tasks.direct.bimanual_hoi_s0.domain import DomainConfig, DomainRandomization
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.adaptive_reset import AdaptiveReset, AdaptiveResetConfig
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.competence import Competence, CompetenceConfig


class Reward:
    position_m, rotation_rad = .03, .35


def controller(states=320, worlds=64, **settings):
    sampler = AdaptiveReset(torch.arange(states - 1), states, worlds, 0, Reward, AdaptiveResetConfig())
    return Competence(sampler, states, CompetenceConfig(friction_easy=(.7, .9), **settings), 10)


def drawn(competence, frame, worlds=64):
    domain = DomainRandomization(replace(DomainConfig(), friction_factors=(.28, .38)))
    domain.friction_curriculum = competence
    env = SimpleNamespace(num_envs=worlds, device="cpu", rng=torch.Generator().manual_seed(1),
                          batch=SimpleNamespace(stream=nullcontext, set_domain=lambda factors: None))
    domain.reset(env, torch.ones(worlds, dtype=torch.bool), torch.full((worlds,), frame))
    return domain.factors[:, 0]


def test_unlearned_phases_keep_easy_friction_and_learned_ones_reach_the_target():
    c = controller(phase_horizon=2)
    c.recent[:, 0] = 50 * c.width                 # every phase visited
    c.recent[c.bins // 2:, 1] = 25                # the second half still fails half of the time
    for _ in range(40):
        c._update()
    assert (c.grip[:c.bins // 2] == 1).all() and (c.grip[c.bins // 2:] == 0).all()
    learned, hard = drawn(c, 0), drawn(c, 300)
    assert .28 <= learned.min() and learned.max() <= .38
    assert .7 <= hard.min() and hard.max() <= .9
    # An episode that runs into an unlearned phase starts with its easy friction.
    assert drawn(c, (c.bins // 2 - 1) * c.width).min() >= .7


def test_the_deadline_brings_every_phase_to_the_target():
    c = controller()
    c.iteration = 4000
    c._update()
    assert (c.grip == 1).all()
