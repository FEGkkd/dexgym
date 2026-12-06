"""Frozen Cube1 physical task and configurable V1-E learner settings."""

from dataclasses import replace
from hashlib import sha256
from pathlib import Path

from dexgym.algorithms.supermimic.dex_reference.config import SuperMimicConfig

from ..cube1_tracking import make_env
from ..mdp import RewardConfig, TerminationConfig
from ..ppo_train import load_checkpoint_models
from ..reference.cube1 import CLIP_ID, ROBOT_SHA


PPO6000_SHA256 = "778b2da62a7ba0d38edcf39fee1e4ee7eedf41ad5bd5b43a17b3ab89b18c8102"
PPO6000_TRANSITIONS = 1_572_864_000
V1E_ENV_HORIZON = 150
R0_GRAVITY = 1.0
R0_REWARD = RewardConfig(linear_velocity_m_s=.35, angular_velocity_rad_s=5., relative_position_m=.025)


def make_physical_env(model, reference, starts, *, num_envs=512, device="cuda:0", seed=49,
                      reward_config=R0_REWARD, horizon=V1E_ENV_HORIZON,
                      termination_config=TerminationConfig()):
    """Build the same Cube1 physics and RSI used by V1-D at normal gravity."""
    if reference.recording != CLIP_ID or reference.sha256 != ROBOT_SHA:
        raise ValueError("V1-E requires the published Cube1 reference")
    env = make_env(model, reference, starts, num_envs, R0_GRAVITY, device, reward_config=reward_config)
    env.set_curriculum(horizon, R0_GRAVITY)
    env.config = replace(env.config, seed=seed, termination=termination_config)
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
