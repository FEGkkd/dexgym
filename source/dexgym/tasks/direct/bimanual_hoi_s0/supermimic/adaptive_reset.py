"""Reference reset proposals informed by executed physical intervals."""

from dataclasses import asdict, dataclass, replace
from math import isfinite

import numpy as np
import torch


@dataclass(frozen=True)
class AdaptiveResetConfig:
    first_frame_fraction: float = .25
    uniform_rsi_fraction: float = .50
    adaptive_rsi_fraction: float = .25
    bin_width: int = 32
    minimum_visits: int = 32
    minimum_supported_bins: int = 4
    prior_visits: int = 32
    uniform_floor_fraction: float = .50
    max_adaptive_bin_probability: float = .12
    refresh_every: int = 16
    forget_every: int = 256
    # Start-conditioned credit: share of the difficulty score from the failure rate of whole episodes that
    # STARTED in a phase (failures caused upstream by drift), instead of only where the failure happened.
    start_credit: float = 0.

    def __post_init__(self):
        fractions = self.first_frame_fraction, self.uniform_rsi_fraction, self.adaptive_rsi_fraction
        if any(not isfinite(value) or value < 0 for value in fractions) or abs(sum(fractions) - 1.) > 1.e-9:
            raise ValueError("Reset mixture fractions must be nonnegative and sum to one")
        counts = (self.bin_width, self.minimum_visits, self.minimum_supported_bins, self.prior_visits,
                  self.refresh_every, self.forget_every)
        if min(counts) < 1 or not 0 < self.max_adaptive_bin_probability <= 1 or not 0 < self.uniform_floor_fraction <= 1:
            raise ValueError("Reset bins, support, refresh period and probability bounds must be positive")


class AdaptiveReset:
    """Maintain phase difficulty on the simulator device and sample qualified frames."""

    statistics = ("visits", "failures", "drops", "tracking_error_sum", "low_reward_sum", "contact_pairs", "contact_switches")
    components = ("first_frame", "uniform_rsi", "adaptive_rsi", "adaptive_cold_fallback")
    scale = 4096

    def __init__(self, starts, num_states, count, seed, reward, config=AdaptiveResetConfig()):
        self.config = config
        self.device = starts.device
        self.num_states = num_states
        self.count = count
        self.starts = starts
        self.reward = reward
        self.generator = torch.Generator(device=self.device).manual_seed(seed)
        self.ticks = 0
        bins = (num_states - 2) // config.bin_width + 1
        groups = [[] for _ in range(bins)]
        for frame in starts.tolist():
            groups[frame // config.bin_width].append(frame)
        valid_bins = [index for index, frames in enumerate(groups) if frames]
        self.valid_bins = torch.tensor(valid_bins, dtype=torch.long, device=self.device)
        group_width = max(map(len, groups))
        table = [groups[index] + [groups[index][0]] * (group_width - len(groups[index])) for index in valid_bins]
        self.table = torch.tensor(table, dtype=torch.long, device=self.device)
        self.sizes = torch.tensor([len(groups[index]) for index in valid_bins], dtype=torch.long, device=self.device)
        self.probabilities = torch.full((len(valid_bins),), 1. / len(valid_bins), dtype=torch.float32, device=self.device)
        self.ready = torch.zeros((), dtype=torch.bool, device=self.device)
        self.totals = torch.zeros((bins, len(self.statistics)), dtype=torch.long, device=self.device)
        self.recent = torch.zeros_like(self.totals)
        self.mixture_counts = torch.zeros(len(self.components), dtype=torch.long, device=self.device)
        self.reset_counts = torch.zeros(bins, dtype=torch.long, device=self.device)
        self.loaded = torch.zeros((count, 2), dtype=torch.bool, device=self.device)
        self.contact_known = torch.zeros(count, dtype=torch.bool, device=self.device)
        # A segmented reference (command-sequence pool) draws its "first frame" share across segment starts.
        self.first_frames = None
        self.competence = None  # supermimic/competence.py: failures credited to where tracking was first lost
        self.episode_start = torch.full((count,), -1, dtype=torch.long, device=self.device)
        self.episode_failed = torch.zeros(count, dtype=torch.bool, device=self.device)
        self.start_outcomes = torch.zeros((bins, 2), dtype=torch.long, device=self.device)  # episodes, failures
        self.start_recent = torch.zeros_like(self.start_outcomes)

    @torch.no_grad()
    def begin(self, mask, frames):
        """Close the episodes of the reset worlds (credited to their start phase) and open new ones."""
        ended = mask & (self.episode_start >= 0)
        outcome = torch.stack((ended, ended & self.episode_failed), dim=-1).long()
        counts = torch.zeros_like(self.start_outcomes).index_add_(0, self._bins(self.episode_start.clamp_min(0)), outcome)
        self.start_outcomes += counts
        self.start_recent += counts
        self.episode_start = torch.where(mask, frames.long(), self.episode_start)
        self.episode_failed &= ~mask
        if self.competence is not None:
            self.competence.begin(mask)

    def _bins(self, cursor):
        return cursor.div(self.config.bin_width, rounding_mode="floor").clamp(max=len(self.totals) - 1)

    def clear_contact(self, mask):
        self.contact_known &= ~mask
        self.loaded &= ~mask[:, None]

    @torch.no_grad()
    def observe(self, *, cursor, active, failure, dropped, feasible, valid, error, reward, loaded):
        """Attribute every outcome to the reference phase actually executed."""
        keep = active & valid
        self.episode_failed |= (failure | dropped) & keep
        if self.competence is not None:
            self.competence.observe(cursor, keep, (failure | dropped) & keep, error)
        contact_valid = keep & feasible
        contact_pair = contact_valid & self.contact_known
        switched = contact_pair & (loaded != self.loaded).any(-1)
        self.loaded.copy_(loaded & contact_valid[:, None])
        self.contact_known.copy_(contact_valid)
        position, rotation = error[:2]
        tracking = .5 * (position / self.reward.position_m + rotation / self.reward.rotation_rad)
        tracking = tracking.nan_to_num().clamp(0., 2.) * (.5 * self.scale)
        low_reward = (1. - reward.nan_to_num().clamp(0., 1.)) * self.scale
        evidence = torch.stack((keep, failure & keep, dropped & keep, tracking.round(), low_reward.round(),
                                contact_pair, switched), dim=-1).long()
        # Integer reduction is independent of collision-world execution order.
        counts = torch.zeros_like(self.totals).index_add_(0, self._bins(cursor), evidence * keep[:, None])
        self.totals += counts
        self.recent += counts
        self.ticks += 1
        if self.ticks % self.config.forget_every == 0:
            self.recent.sub_((self.recent + 3).div(4, rounding_mode="floor"))
            self.start_recent.sub_((self.start_recent + 3).div(4, rounding_mode="floor"))
        if self.ticks % self.config.refresh_every == 0:
            self._refresh()

    def _refresh(self):
        config = self.config
        visits, failures, drops, error, low_reward, contact_pairs, switches = self.recent[self.valid_bins].float().unbind(-1)
        supported = visits >= config.minimum_visits
        self.ready.copy_(supported.sum() >= min(config.minimum_supported_bins, len(self.valid_bins)))
        sample_denom = visits + config.prior_visits
        score = ((failures + drops) / sample_denom
                 + .5 * (error + low_reward) / (sample_denom * self.scale)
                 + .5 * switches / (contact_pairs + config.prior_visits))
        prior = (score * supported).sum() / supported.sum().clamp_min(1)
        score = torch.where(supported, score, prior)
        if config.start_credit > 0:
            episodes, failed = self.start_recent[self.valid_bins].float().unbind(-1)
            rate = (failed + 1.) / (episodes + 2.)
            score = ((1. - config.start_credit) * score / score.mean().clamp_min(1.e-8)
                     + config.start_credit * rate / rate.mean().clamp_min(1.e-8))
        if self.competence is not None and self.competence.config.hazard_credit > 0:
            share = self.competence.config.hazard_credit
            hazard = self.competence.hazard()[self.valid_bins] + 1.e-3
            score = (1. - share) * score / score.mean().clamp_min(1.e-8) + share * hazard / hazard.mean()
        center = score - score.mean()
        uniform = 1. / len(self.valid_bins)
        floor = uniform * config.uniform_floor_fraction
        cap = max(uniform, config.max_adaptive_bin_probability)
        factor = torch.minimum((cap - uniform) / center.amax().clamp_min(1.e-8),
                               (uniform - floor) / (-center.amin()).clamp_min(1.e-8))
        self.probabilities.copy_(uniform + center * (.99 * factor))

    @torch.no_grad()
    def sample(self, mask):
        config = self.config
        draw = torch.rand(self.count, device=self.device, generator=self.generator)
        uniform = self.starts[torch.randint(len(self.starts), (self.count,), device=self.device, generator=self.generator)]
        cumulative = self.probabilities.cumsum(0)
        adaptive_draws = torch.rand(self.count, device=self.device, generator=self.generator) * cumulative[-1]
        chosen_bin = torch.searchsorted(cumulative, adaptive_draws).clamp_max(len(cumulative) - 1)
        within_bin = torch.rand(self.count, device=self.device, generator=self.generator) * self.sizes[chosen_bin]
        adaptive = self.table[chosen_bin, within_bin.long()]
        first = draw < config.first_frame_fraction
        adaptive_draw = draw >= (config.first_frame_fraction + config.uniform_rsi_fraction)
        use_adaptive = adaptive_draw & self.ready
        if self.first_frames is None:
            opening = 0
        else:
            pick = torch.randint(len(self.first_frames), (self.count,), device=self.device, generator=self.generator)
            opening = self.first_frames[pick]
        frames = torch.where(first, opening, torch.where(use_adaptive, adaptive, uniform))
        component = torch.where(first, 0, torch.where(adaptive_draw, torch.where(self.ready, 2, 3), 1))
        self.mixture_counts.index_add_(0, component, mask.long())
        self.reset_counts.index_add_(0, self._bins(frames), mask.long())
        return frames

    def state_dict(self):
        fields = ("totals", "recent", "mixture_counts", "reset_counts", "probabilities", "ready", "loaded", "contact_known",
                  "start_outcomes", "start_recent")
        return {"config": asdict(self.config), "rng": self.generator.get_state(), "ticks": self.ticks,
                "starts": self.starts.cpu().clone(), "num_states": self.num_states,
                **{name: getattr(self, name).cpu().clone() for name in fields}}

    def load_state_dict(self, state):
        if (state["config"] != asdict(self.config) or state["num_states"] != self.num_states
                or not torch.equal(state["starts"].cpu(), self.starts.cpu())):
            raise ValueError("Adaptive reset checkpoint has different phase support")
        for name in ("totals", "recent", "mixture_counts", "reset_counts", "probabilities", "ready", "loaded", "contact_known",
                     "start_outcomes", "start_recent"):
            if name not in state:
                continue
            target = getattr(self, name)
            if state[name].shape != target.shape or state[name].dtype != target.dtype:
                raise ValueError(f"Invalid reset checkpoint field {name}")
            target.copy_(state[name])
        self.generator.set_state(state["rng"].cpu())
        self.ticks = state["ticks"]

    def metrics(self):
        totals = self.totals.tolist()
        probabilities = dict(zip(self.valid_bins.tolist(), self.probabilities.tolist(), strict=True))
        return {"ready": bool(self.ready), "steps": self.ticks, "config": asdict(self.config),
                "mixture_counts": dict(zip(self.components, self.mixture_counts.tolist(), strict=True)),
                "phases": [{"first_frame": index * self.config.bin_width,
                            "last_frame": min((index + 1) * self.config.bin_width - 1, self.num_states - 1),
                            "reset_count": resets, "adaptive_probability": probabilities.get(index, 0.),
                            **dict(zip(self.statistics, (row[0], row[1], row[2], row[3] / self.scale,
                                                        row[4] / self.scale, row[5], row[6]), strict=True))}
                           for index, (row, resets) in enumerate(zip(totals, self.reset_counts.tolist(), strict=True))]}


def enable_full_reference(env, *, adaptive=False, config=AdaptiveResetConfig()):
    """Keep every qualified start that has at least one remaining control interval."""
    if env.progress is not None:
        raise ValueError("Enable full-reference episodes before resetting the simulator")
    if 0 not in env.qualified:
        raise ValueError("Full-reference episodes require a physically qualified frame zero")
    env.config = replace(env.config, full_reference_episode=True)
    env.set_curriculum(env.num_states - 1, 1.)
    if adaptive:
        env.reset_sampler = AdaptiveReset(env.starts, env.num_states, env.num_envs, env.config.seed + 1,
                                         env.config.reward, config)
        if getattr(env, "segment_stop", None) is not None:
            openings = np.intersect1d(env.segment_starts, env.starts.cpu().numpy())
            if len(openings) != len(env.segment_starts):
                raise ValueError("Every command-sequence segment must start from a qualified frame")
            env.reset_sampler.first_frames = torch.as_tensor(openings, dtype=torch.long, device=env.device)
    return env.reset_sampler
