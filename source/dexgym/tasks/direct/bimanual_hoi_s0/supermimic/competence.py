"""Competence-driven curriculum for tracking one reference clip (DEXGYM_COMPETENCE='{...}').

One set of per-phase statistics, measured on the physical rollouts, drives every training-only schedule:
  hazard h_b      failures whose loss of tracking BEGAN in phase b (minus a short lead) per pass through b.
                  The step that ends an episode lags the first tracking loss by about 80-150 controls, so
                  crediting the end phase trains the wrong part of the clip.
  survival S      prod_b (1 - h_b): estimated probability of tracking the whole clip, without full rollouts.
Used for: reset sampling (AdaptiveReset.hazard_credit), a per-phase rotation tolerance that ratchets down where
episodes no longer end, and the disturbance / arm-model level, which rises only while S is high enough
(a late deadline guarantees that the full level is trained).
"""

from dataclasses import asdict, dataclass, replace
import json
import os

import numpy as np
import torch


@dataclass(frozen=True)
class CompetenceConfig:
    onset_rotation_deg: float = 15.
    onset_position_mm: float = 20.
    lead: int = 16
    hazard_credit: float = .7       # 0: resets credit the phase where the episode ended
    tolerance: bool = True          # False: keep the fixed training termination
    tolerance_start_deg: float = 60.
    tolerance_min_deg: float = 25.
    tolerance_decay: float = .97
    tolerance_gate: float = .02     # tighten a phase while fewer than this share of passes end in it
    gate_disturbance: bool = True   # False: keep the iteration ramps
    survival_gate: float = .3
    level_iterations: int = 1000
    deadline: tuple = (1000, 3000)
    late_wm_batches: int = 5        # world-model updates per iteration once the full level is reached (0: unchanged)
    phase_levels: bool = False      # True: every phase has its own disturbance / arm level, raised once learned
    phase_gate: float = .1          # raise a phase's level while its hazard stays below this
    phase_step: float = .1
    phase_horizon: int = 6          # an episode takes the mean level of the phases it meets first
    phase_deadline: tuple = (2500, 4000)
    friction_easy: tuple | None = None  # friction-factor range a phase starts from; it slides to the training
                                        # range of DomainConfig.friction_factors as that phase is learned
    friction_gate: float = .15
    friction_step: float = .05
    friction_deadline: tuple = (2500, 4000)
    minimum_passes: int = 20
    update_every: int = 64          # physical control steps


class Competence:
    def __init__(self, sampler, num_states, config, persistence):
        self.config, self.sampler = config, sampler
        self.device, self.width = sampler.device, sampler.config.bin_width
        self.bins = len(sampler.totals)
        n, dev = sampler.count, self.device
        self.lost = torch.zeros(n, dtype=torch.bool, device=dev)
        self.onset = torch.zeros(n, dtype=torch.long, device=dev)
        self.recent = torch.zeros((self.bins, 3), device=dev)  # visits, onset failures, ending failures
        self.frame_bin = (torch.arange(num_states, device=dev) // self.width).clamp(max=self.bins - 1)
        self.radians = torch.full((num_states,), float(np.radians(config.tolerance_start_deg)), device=dev)
        self.persistence = persistence
        self.level, self.ticks, self.iteration = 0., 0, 0
        self.levels = torch.zeros(self.bins, device=dev)
        self.grip = torch.zeros(self.bins, device=dev)  # 0: easy friction, 1: the training range

    # --- statistics -------------------------------------------------------------------------------------
    @torch.no_grad()
    def observe(self, cursor, keep, failed, error):
        c = self.config
        bad = ((error[1] > float(np.radians(c.onset_rotation_deg))) | (error[0] > c.onset_position_mm / 1000.)) & keep
        self.onset = torch.where(bad & ~self.lost, cursor, self.onset)
        self.lost = bad
        source = (torch.where(bad, self.onset, cursor) - c.lead).clamp_min(0)
        end, start = self.sampler._bins(cursor), self.sampler._bins(source)
        self.recent[:, 0].index_add_(0, end, keep.float())
        self.recent[:, 1].index_add_(0, start, failed.float())
        self.recent[:, 2].index_add_(0, end, failed.float())
        self.ticks += 1
        if self.ticks % c.update_every == 0:
            self._update()
        if self.ticks % self.sampler.config.forget_every == 0:
            self.recent *= .5

    def begin(self, mask):
        self.lost &= ~mask

    def passes(self):
        return self.recent[:, 0] / self.width

    def hazard(self):
        return (self.recent[:, 1] / self.passes().clamp_min(1.)).clamp(0., 1.)

    def survival(self):
        return float((1. - self.hazard()).prod())

    @torch.no_grad()
    def _update(self):
        c = self.config
        if c.phase_levels:
            learned = (self.hazard() < c.phase_gate) & (self.passes() >= c.minimum_passes)
            first, last = c.phase_deadline
            floor = min(1., max(0., (self.iteration - first) / (last - first)))
            self.levels = (self.levels + c.phase_step * learned).clamp(min=floor, max=1.)
        if c.friction_easy is not None:
            learned = (self.hazard() < c.friction_gate) & (self.passes() >= c.minimum_passes)
            first, last = c.friction_deadline
            floor = min(1., max(0., (self.iteration - first) / (last - first)))
            self.grip = (self.grip + c.friction_step * learned).clamp(min=floor, max=1.)
        if not c.tolerance:
            return
        ending = self.recent[:, 2] / self.passes().clamp_min(1.)
        tighten = (ending < c.tolerance_gate) & (self.passes() >= c.minimum_passes)
        factor = torch.where(tighten, c.tolerance_decay, 1.)[self.frame_bin]
        # In place: rollouts and imagination read the same tensor.
        self.radians.mul_(factor).clamp_(min=float(np.radians(c.tolerance_min_deg)))

    # --- controls ---------------------------------------------------------------------------------------
    def limits_at(self, cursor, normal_radians, normal_steps):
        if not self.config.tolerance:
            return normal_radians, normal_steps
        return self.radians[cursor], normal_steps

    def limits(self):
        degrees = torch.rad2deg(self.radians)
        return float(degrees.mean()), self.persistence

    def episode_levels(self, frames):
        first = self.sampler._bins(frames)
        ahead = (first[:, None] + torch.arange(self.config.phase_horizon, device=self.device)).clamp(max=self.bins - 1)
        level = self.levels[ahead].mean(-1)
        return level, ((level - .25) / .75).clamp(.05, 1.)

    def episode_grip(self, frames):
        """Difficulty of the friction an episode starting at `frames` gets: the least learned phase it meets first."""
        first = self.sampler._bins(frames)
        ahead = (first[:, None] + torch.arange(self.config.phase_horizon, device=self.device)).clamp(max=self.bins - 1)
        return self.grip[ahead].amin(-1)

    def advance_level(self, iteration):
        c = self.config
        if iteration > c.deadline[0] // 4 and self.survival() >= c.survival_gate:
            self.level += 1. / c.level_iterations
        first, last = c.deadline
        self.level = min(1., max(self.level, (iteration - first) / (last - first)))
        return self.level, min(1., max(.05, (self.level - .25) / .75))

    def metrics(self):
        degrees = torch.rad2deg(self.radians)
        first = torch.arange(self.bins, device=self.device) * self.width
        return dict(survival=self.survival(), level=float(self.levels.mean()) if self.config.phase_levels else self.level,
                    grip_levels=[round(x, 2) for x in self.grip.tolist()],
                    phase_levels=[round(x, 2) for x in self.levels.tolist()], hazard=[round(x, 4) for x in self.hazard().tolist()],
                    tolerance_deg=[round(x, 1) for x in degrees[first.clamp(max=len(degrees) - 1)].tolist()],
                    reset_probability=[round(x, 4) for x in self.sampler.probabilities.tolist()])


def attach(physical, engine):
    """Install the controller described by DEXGYM_COMPETENCE; returns None when it is not set."""
    text = os.environ.get("DEXGYM_COMPETENCE")
    if not text:
        return None
    settings = json.loads(text)
    for key in ("deadline", "phase_deadline", "friction_deadline", "friction_easy"):
        if settings.get(key) is not None:
            settings[key] = tuple(settings[key])
    config = CompetenceConfig(**settings)
    if physical.orientation_relaxation is not None:
        raise ValueError("The competence tolerance replaces the orientation relaxation schedule")
    sampler = physical.reset_sampler
    controller = Competence(sampler, physical.num_states, config, physical.config.termination.persistence_steps)
    sampler.competence = controller
    if config.tolerance:
        physical.orientation_relaxation = controller
    if config.friction_easy is not None:
        if physical.domain is None or physical.domain.config.friction_factors is None:
            raise ValueError("The friction curriculum needs DEXGYM_DOMAIN_FRICTION_FACTORS as its target range")
        physical.domain.friction_curriculum = controller
    engine.competence = controller
    print(json.dumps(dict(event="competence", config=asdict(config))), flush=True)
    return controller
