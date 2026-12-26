"""Frozen Cube1 physical task and configurable V1-E learner settings."""

import os
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

from dexgym.algorithms.supermimic.dex_reference.config import SuperMimicConfig

from ..assets import load_object_asset
from ..cube1_tracking import make_env
from ..env import EnvConfig, TrackingEnv
from ..contact_reduce import WarpContactReduction
from ..mdp import ActionScales, RewardConfig, TerminationConfig
from ..ppo_train import load_checkpoint_models
from ..reference.cube1 import CLIP_ID, ROBOT_SHA
from ..reference.loader import OBJECT_ASSET_ID as REMOTE_ASSET_ID, REMOTE_REFERENCE_SHA256S


PPO6000_SHA256 = "778b2da62a7ba0d38edcf39fee1e4ee7eedf41ad5bd5b43a17b3ab89b18c8102"
PPO6000_TRANSITIONS = 1_572_864_000
V1E_ENV_HORIZON = 150
R0_GRAVITY = 1.0
R0_REWARD = RewardConfig(linear_velocity_m_s=.35, angular_velocity_rad_s=5., relative_position_m=.025)


def make_physical_env(model, reference, starts, *, num_envs=512, device="cuda:0", seed=49,
                      reward_config=R0_REWARD, horizon=V1E_ENV_HORIZON,
                      termination_config=TerminationConfig(), action_config=ActionScales(),
                      fused_remote_contacts=False):
    """Use the validated physical scene and RSI of the selected frozen reference."""
    if reference.object_asset_id == REMOTE_ASSET_ID and reference.sha256 in REMOTE_REFERENCE_SHA256S:
        config = EnvConfig(num_envs=num_envs, device=device, seed=seed, horizon=horizon,
                           gravity=R0_GRAVITY, contacts_per_world=128, constraints_per_world=1536,
                           reward=reward_config, action=action_config, termination=termination_config)
        env = TrackingEnv(config, model=model, reference=reference, qualified_frames=starts)
        if fused_remote_contacts and env.device.type == "cuda":
            with env.batch.stream():
                env.batch._contacts = WarpContactReduction(env.batch)
    elif reference.object_asset_id == "cube1" and reference.sha256 != ROBOT_SHA:
        # A v3-library Cube1 clip under the V1-G contract; one box collider needs fewer constraint rows.
        contacts, constraints = (int(x) for x in os.environ.get("DEXGYM_SIM_LIMITS", "128,512").split(","))
        config = EnvConfig(num_envs=num_envs, device=device, seed=seed, horizon=horizon,
                           gravity=R0_GRAVITY, contacts_per_world=contacts, constraints_per_world=constraints,
                           reward=reward_config, action=action_config, termination=termination_config)
        env = TrackingEnv(config, model=model, reference=reference, qualified_frames=starts)
        if fused_remote_contacts and env.device.type == "cuda":
            with env.batch.stream():
                env.batch._contacts = WarpContactReduction(env.batch)
    elif load_object_asset(reference.object_asset_id).library_directory is not None:
        # A registered object with convex parts, on a table when the clip was recorded on one.
        config = EnvConfig(num_envs=num_envs, device=device, seed=seed, horizon=horizon,
                           gravity=R0_GRAVITY, contacts_per_world=192, constraints_per_world=1024,
                           reward=reward_config, action=action_config, termination=termination_config)
        env = TrackingEnv(config, model=model, reference=reference, qualified_frames=starts)
        if fused_remote_contacts and env.device.type == "cuda":
            with env.batch.stream():
                env.batch._contacts = WarpContactReduction(env.batch)
    elif reference.recording == CLIP_ID and reference.sha256 == ROBOT_SHA:
        env = make_env(model, reference, starts, num_envs, R0_GRAVITY, device, reward_config=reward_config)
    else:
        raise ValueError("Expected a frozen Cube1 or remote-control reference")
    env.set_curriculum(horizon, R0_GRAVITY)
    env.config = replace(env.config, seed=seed, termination=termination_config, action=action_config)
    env.rng.manual_seed(seed)
    return env


def load_teacher(checkpoint, reference, device):
    """Check artifact identity before constructing the deterministic PPO actor."""
    path = Path(checkpoint)
    if sha256(path.read_bytes()).hexdigest() != PPO6000_SHA256:
        raise ValueError("Checkpoint hash differs from the published PPO6000 artifact")
    actor, _, payload = load_checkpoint_models(path, device)
    if (payload["update"], payload["transitions"], payload["horizon"], payload["gravity"]) != (
        6000, PPO6000_TRANSITIONS, V1E_ENV_HORIZON, R0_GRAVITY,
    ):
        raise ValueError("Checkpoint does not match V1-D's final training stage")
    if reference.sha256 != ROBOT_SHA or payload["reference_sha256"] != reference.sha256:
        raise ValueError("Checkpoint and reference identities do not agree")
    return actor, payload


def make_learner_config(**overrides):
    """Defaults for the controlled warm-start experiment."""
    defaults = dict(
        seed=49, max_iterations=400, warmup_steps=128, buffer_steps=128,
        wm_only_iters=400, wm_window=8, wm_batch=768, wm_batches=3,
        wm_hidden=(1280, 1280, 1280), wm_failure_frac=0.,
        contact_weight=.1, horizon=8, pi_batch=384, critic_epochs=3,
        lr=.00011, actor_lr=.00004, utd=.5, gamma=.99, lam=.95,
        actor_bootstrap_weight=.65, failure_head=True, failure_warmup_iters=0,
        holdout_fraction=.1, amp=False, compile=False, compile_policy=False,
        profile_training=True, save_interval=100, log_interval=20,
    )
    return SuperMimicConfig(**(defaults | overrides))
