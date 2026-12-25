"""Structured action persistence and executed-command coverage for Cube1."""

import torch

from ..mdp import ACTION_DIM, conjugate, log_so3, quaternion_product, rotate, bound_action
from .codec import CommandCodec


BEHAVIORS = ("ppo", "ppo_perturbed", "structured", "zero")
PROPORTIONS = (.4, .3, .2, .1)
TRANSLATION = (slice(40, 43), slice(43, 46))
ROTATION = (slice(46, 49), slice(49, 52))


def pulse_templates():
    """Cover each channel plus coupled finger, wrist and finger–wrist patterns."""
    directions = list(torch.eye(ACTION_DIM))
    for side in range(2):
        start = side * 20
        hand = torch.zeros(ACTION_DIM)
        hand[start + 1:start + 20:4] = 1.
        hand[start + 2:start + 20:4] = torch.tensor([.7, -.4, .7, -.4, .7])
        directions.extend((hand, hand.clone()))
        directions[-1][TRANSLATION[side]] = torch.tensor([.6, 0., .5])
        directions[-1][ROTATION[side]] = torch.tensor([0., .4, 0.])
        for finger in range(5):
            start = side * 20 + finger * 4
            flexion = torch.zeros(ACTION_DIM)
            flexion[start + 1:start + 4] = torch.tensor([1., .8, .6])
            directions.append(flexion)
        for axes in (TRANSLATION, ROTATION):
            for signs in ((1., 1., 1.), (1., -1., 1.), (-1., 1., 1.)):
                coupled = torch.zeros(ACTION_DIM)
                coupled[axes[side]] = torch.tensor(signs) / 3**.5
                directions.append(coupled)
    for handedness in (-1., 1.):
        fingers = torch.zeros(ACTION_DIM)
        for side in range(2):
            fill = 1. if side == 0 else handedness
            fingers[side * 20 + 1:side * 20 + 20:4] = fill
            fingers[side * 20 + 2:side * 20 + 20:4] = .6 * fill
        directions.extend((fingers, fingers.clone()))
        directions[-1][40:] = torch.tensor([1., 0., 1., handedness, 0., handedness,
                                             0., .5, 0., 0., .5 * handedness, 0.]) * .5
        for axes in (TRANSLATION, ROTATION):
            wrist = torch.zeros(ACTION_DIM)
            wrist[axes[0]] = torch.tensor([0., .7, .7])
            wrist[axes[1]] = torch.tensor([0., .7, .7]) * handedness
            directions.append(wrist)
    return torch.stack(directions)


class StructuredExplorer:
    """Choose a behavior on reset and hold signed actions for one to eight ticks."""

    def __init__(self, num_envs, device, *, seed=49, proportions=PROPORTIONS,
                 perturb_amplitude=.18, exploration_amplitude=.55):
        weights = torch.as_tensor(proportions, dtype=torch.float32, device=device)
        if (weights.shape != (len(BEHAVIORS),) or not torch.isfinite(weights).all()
                or (weights < 0).any() or abs(float(weights.sum()) - 1.) > 1e-6):
            raise ValueError("Expected four behavior proportions summing to one")
        if not 0 < perturb_amplitude <= exploration_amplitude <= 1:
            raise ValueError("Pulse amplitudes must fit the normalized residual range")
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.weights = weights
        self.generator = torch.Generator(device=self.device).manual_seed(seed)
        self.templates = pulse_templates().to(self.device)
        self.episode = torch.full((num_envs,), -1, dtype=torch.long, device=self.device)
        self.behavior_id = torch.zeros_like(self.episode)
        self.remaining = torch.zeros_like(self.episode)
        self.pulse = torch.zeros(num_envs, ACTION_DIM, device=self.device)
        self.amplitude = (perturb_amplitude, exploration_amplitude)

    def __call__(self, actor_raw, episode_id):
        if actor_raw.shape != (self.num_envs, ACTION_DIM) or episode_id.shape != (self.num_envs,):
            raise ValueError("Explorer expects a vectorized batch of 52D actions and episode identifiers")
        reset = episode_id != self.episode
        draw = torch.multinomial(self.weights, self.num_envs, replacement=True, generator=self.generator)
        self.behavior_id = torch.where(reset, draw, self.behavior_id)
        new = reset | (self.remaining <= 0)
        direction = torch.randint(len(self.templates), self.episode.shape, device=self.device, generator=self.generator)
        sign = 2 * torch.randint(2, self.episode.shape, device=self.device, generator=self.generator) - 1
        duration = torch.randint(1, 9, self.episode.shape, device=self.device, generator=self.generator)
        self.pulse = torch.where(new[:, None], self.templates[direction] * sign[:, None], self.pulse)
        self.remaining = torch.where(new, duration, self.remaining) - 1
        self.episode.copy_(episode_id)
        kind = self.behavior_id[:, None]
        # Only the perturbation uses the bounded teacher as its center so it
        # can move back from saturated axes. The pure PPO mean stays raw.
        perturbed = bound_action(actor_raw) + self.amplitude[0] * self.pulse
        structured = self.amplitude[1] * self.pulse
        return torch.where(kind == 0, actor_raw,
                           torch.where(kind == 1, perturbed, torch.where(kind == 2, structured, 0.)))

    def state_dict(self):
        return dict(generator=self.generator.get_state(),
                    **{name: getattr(self, name).cpu().clone() for name in
                       ("episode", "behavior_id", "remaining", "pulse")})

    def load_state_dict(self, state):
        self.generator.set_state(state["generator"].cpu())
        for name in ("episode", "behavior_id", "remaining", "pulse"):
            getattr(self, name).copy_(state[name])


def executed_residual(command, finger_goal, wrist_goal, scales):
    """Convert the measured command back to normalized residual coordinates."""
    issued = CommandCodec.decode(command)
    inverse = conjugate(wrist_goal[..., 3:])
    translation = rotate(inverse, issued.wrist_pose[..., :3] - wrist_goal[..., :3])
    rotation = log_so3(quaternion_product(inverse, issued.wrist_pose[..., 3:]))
    return torch.cat(((issued.finger_q - finger_goal) / scales.finger_rad,
                      translation.flatten(-2) / scales.translation_m,
                      rotation.flatten(-2) / scales.rotation_rad), dim=-1)


@torch.no_grad()
def coverage_report(replay, *, effect_floor=.02, row_chunk=64):
    """Counts and signed coverage use physically applied commands rather than raw actions."""
    if not replay.size or not 0 < effect_floor < 1 or row_chunk < 1:
        raise ValueError("Coverage requires a nonempty replay and valid thresholds")
    env = replay.physics.physical_env
    device = env.device
    names = ("ppo", "ppo_perturbed", "structured", "zero", "online")
    splits = ("train", "development", "qualification")
    count_keys = ("transitions", "valid_dynamics", "valid_non_rejected", "projected_non_rejected", "physical_substeps",
                  "task_failure", "numerical_failure", "solver_overflow", "partial_interval", "command_infeasible",
                  "single_loaded_hand", "both_loaded_hands", "penetration_over_10mm", "truncated", "reference_end",
                  "left_contact_acquired", "right_contact_acquired", "left_contact_released", "right_contact_released")
    counts = torch.zeros(len(splits), len(names), len(count_keys), dtype=torch.long, device=device)
    signs = torch.zeros(len(splits), len(names), 2, ACTION_DIM, dtype=torch.long, device=device)
    rows = replay.chronological()
    predecessor = torch.cat((rows[:1], rows[:-1]))
    for block, previous in zip(rows.split(row_chunk), predecessor.split(row_chunk), strict=True):
        d = {k: replay.data[k][block].to(device) for k in (
            "u", "c", "requested", "source_id", "behavior_id", "next_reference_cursor", "valid", "command_infeasible",
            "physical_substeps", "task_failure", "numerical_failure", "solver_overflow", "partial_interval",
            "contact_fraction", "penetration_m", "truncated", "reference_end", "episode_id", "generation_id"
        )}
        index = d["next_reference_cursor"]
        finger_base = env.ref["q_ref"][index]
        if "finger_squeeze" in env.ref:
            finger_base = finger_base + env.ref["finger_squeeze"][index]
        executed = executed_residual(d["u"], finger_base, env.ref["wrist_pose_ref"][index], env.config.action)
        loaded = (d["contact_fraction"].unflatten(-1, (2, 6)) > 0).any(-1)
        ncontacts = loaded.sum(-1)
        prior = (replay.data["contact_fraction"][previous].to(device).unflatten(-1, (2, 6)) > 0).any(-1)
        linked = (replay.ticks[block] - replay.ticks[previous] == 1).to(device)[:, None] & d["valid"]
        linked &= replay.data["valid"][previous].to(device) & ~replay.data["done"][previous].to(device)
        for name in ("episode_id", "generation_id"):
            linked &= replay.data[name][previous].to(device) == d[name]
        acquired = linked[..., None] & ~prior & loaded
        released = linked[..., None] & prior & ~loaded
        behavior = torch.where(d["behavior_id"] < 0, len(names) - 1, d["behavior_id"])
        admitted = d["valid"] & ~d["command_infeasible"]
        moved = (d["c"] - d["requested"]).abs().amax(-1) > 1e-5
        for split in range(len(splits)):
            for mode in range(len(names)):
                pool = (d["source_id"] == split) & (behavior == mode)
                valid = admitted & pool
                counts[split, mode] += torch.stack((
                    pool.sum(), (d["valid"] & pool).sum(), valid.sum(), (moved & valid).sum(),
                    (d["physical_substeps"] * pool).sum(), (d["task_failure"] & pool).sum(),
                    (d["numerical_failure"] & pool).sum(), (d["solver_overflow"] & pool).sum(),
                    (d["partial_interval"] & pool).sum(), (d["command_infeasible"] & pool).sum(),
                    ((ncontacts == 1) & d["valid"] & pool).sum(),
                    ((ncontacts == 2) & d["valid"] & pool).sum(),
                    ((d["penetration_m"].amax(-1) > .01) & d["valid"] & pool).sum(),
                    (d["truncated"] & pool).sum(), (d["reference_end"] & pool).sum(),
                    (acquired[..., 0] & pool).sum(), (acquired[..., 1] & pool).sum(),
                    (released[..., 0] & pool).sum(), (released[..., 1] & pool).sum(),
                ))
                signs[split, mode, 0] += ((executed > effect_floor) & valid[..., None]).sum((0, 1))
                signs[split, mode, 1] += ((executed < -effect_floor) & valid[..., None]).sum((0, 1))
    total = counts.sum((0, 1)).tolist()
    signs = signs.tolist()
    summary = {}
    for i, split in enumerate(splits):
        summary[split] = {}
        for j, behavior in enumerate(names):
            pos, neg = signs[i][j]
            summary[split][behavior] = dict(
                zip(count_keys, counts[i, j].tolist(), strict=True),
                positive_executed_components=pos, negative_executed_components=neg,
                axes_explored_in_both_signs=sum(a > 0 and b > 0 for a, b in zip(pos, neg, strict=True)),
            )
    return dict(total=dict(zip(count_keys, total, strict=True)), splits=summary, normalized_effect_floor=effect_floor,
                protected_prefix_steps=replay.reserve_steps, collection_steps=replay.steps_added)
