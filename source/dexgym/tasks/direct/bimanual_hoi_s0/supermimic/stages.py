"""In-process training stages: switch training-only settings at fixed iterations without a restart.

DEXGYM_STAGES is a JSON list of {"at": ITERATION, ...}; each entry applies before that iteration runs.
Keys (all optional):
  rot_term_deg        training rotation termination limit (degrees)
  rot_precision       [weight, sigma_deg]  (null turns the bonus off)
  pos_precision       [weight, sigma_mm]
  reset               AdaptiveResetConfig field overrides
  reset_focus         null turns the fixed phase window off
  wm_batches          world-model updates per iteration
  replay_priority     [alpha_imagination, alpha_world_model]: phase-difficulty prioritized replay starts
  actor_lr_scale      actor learning rate from here on, x the base rate (replaces --actor-lr-scale)
"""

from dataclasses import asdict, replace
import json
import os

import numpy as np
import torch

from .online_observation import V1G_ACTOR_LR


def load_stages():
    text = os.environ.get("DEXGYM_STAGES")
    if not text:
        return {}
    stages = json.loads(text)
    return {int(stage["at"]): stage for stage in stages}


def apply_stage(engine, stage):
    physical = engine.task.physical
    applied = {}
    if "rot_term_deg" in stage:
        if not hasattr(physical, "base_termination"):
            physical.base_termination = physical.config.termination
        physical.config = replace(physical.config, termination=replace(
            physical.config.termination, rotation_rad=float(np.radians(stage["rot_term_deg"]))))
        applied["rot_term_deg"] = stage["rot_term_deg"]
    if "rot_precision" in stage:
        value = stage["rot_precision"]
        physical.rotation_precision = None if value is None else (float(value[0]), float(np.radians(value[1])))
        applied["rot_precision"] = value
    if "pos_precision" in stage:
        value = stage["pos_precision"]
        physical.position_precision = None if value is None else (float(value[0]), float(value[1]) / 1000.)
        applied["pos_precision"] = value
    if "reset" in stage:
        sampler = physical.reset_sampler
        sampler.config = replace(sampler.config, **stage["reset"])
        sampler.config.__post_init__()
        sampler._refresh()
        applied["reset"] = asdict(sampler.config)
    if "reset_focus" in stage:
        if stage["reset_focus"] is not None:
            raise ValueError("Stages can only turn the fixed reset focus off")
        physical.reset_focus = None
        applied["reset_focus"] = None
    if "wm_batches" in stage:
        engine.wm_batches_override = int(stage["wm_batches"])
        applied["wm_batches"] = engine.wm_batches_override
    if "replay_priority" in stage:
        set_replay_priority(engine, *stage["replay_priority"])
        applied["replay_priority"] = stage["replay_priority"]
    if "actor_lr_scale" in stage:
        scale = float(stage["actor_lr_scale"])
        if not 0. < scale <= 1.:
            raise ValueError("actor_lr_scale of a stage must lie in (0, 1]")
        for optimizer in engine.optimizers_for("actor"):
            for group in optimizer.param_groups:
                group["lr"] = V1G_ACTOR_LR * scale
        applied["actor_lr_scale"] = scale
    tolerance = getattr(physical, "phase_tolerance", None)
    if "tolerance" in stage and tolerance is not None:
        tolerance.configure(**stage["tolerance"])
        applied["tolerance"] = stage["tolerance"]
    return applied


def set_replay_priority(engine, alpha_imagination, alpha_world_model):
    """Prioritize replay starts by the adaptive reset sampler's phase difficulty (same statistics)."""
    buffer = engine.buffer
    buffer.phase_alpha = {True: float(alpha_imagination), False: float(alpha_world_model)}
    buffer.phase_bin_width = engine.task.physical.reset_sampler.config.bin_width
    refresh_replay_priority(engine)


def refresh_replay_priority(engine):
    buffer = engine.buffer
    if max(buffer.phase_alpha.values()) <= 0:
        return None
    sampler = engine.task.physical.reset_sampler
    probabilities = sampler.probabilities.detach().float().cpu()
    weights = torch.full((len(sampler.totals),), float(probabilities.mean()))
    weights[sampler.valid_bins.cpu()] = probabilities
    buffer.phase_weights = weights / weights.max()
    return buffer.phase_weights
