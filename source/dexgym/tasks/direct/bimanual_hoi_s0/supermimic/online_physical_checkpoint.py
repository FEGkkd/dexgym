"""Save and restore the full online Warp batch at a control boundary."""

from dataclasses import asdict

import torch

from .physical_snapshot import _require_eligible, _tensor_fields, _warp_buffers


_WRAPPER_FIELDS = ("_episode", "_auto_reset", "behavior_id")


def _identity(env):
    # A training-only termination override (Cube1) does not change the simulator lanes being restored.
    config = asdict(env.config)
    if getattr(env, "base_termination", None) is not None:
        config["termination"] = asdict(env.base_termination)
    if getattr(env, "base_action", None) is not None:
        config["action"] = asdict(env.base_action)
    if getattr(env, "base_reward", None) is not None:
        config["reward"] = asdict(env.base_reward)
    return {"config": config, "reference_sha256": env.reference.sha256,
            "object_asset_id": env.reference.object_asset_id, "num_states": env.num_states}


def _require_online_warp(env):
    if env.device.type != "cuda" or not env.config.full_reference_episode or env.reset_sampler is None:
        raise ValueError("Online physical resume requires the full-reference Warp training environment")


def _fields(wrapper):
    env = wrapper.physical_env
    result = dict(_warp_buffers(env.batch))
    result.update(_tensor_fields(env.progress, "progress"))
    result.update(_tensor_fields(env.history, "history"))
    result.update((f"replay_env.{name}", getattr(wrapper, name)) for name in _WRAPPER_FIELDS)
    if env.perception is not None:
        result["perception.state"] = env.perception_state
    if env.domain is not None:
        result["domain.factors"] = env.domain.factors
        for name in ("finger_friction", "joint_friction", "finger_stiffness"):  # only with the gaps to the real hand
            if getattr(env.domain, name, None) is not None:
                result[f"domain.{name}"] = getattr(env.domain, name)
    return result


@torch.no_grad()
def capture_physical_checkpoint(wrapper):
    """Capture all lanes, controller history, solver warm start and reset RNGs."""
    env = wrapper.physical_env
    _require_online_warp(env)
    _require_eligible(env)
    if wrapper.common_step_counter != env.cycles or wrapper._observation is None:
        raise ValueError("Checkpoint requires the wrapped simulator at a complete control boundary")
    with env.batch.stream():
        # The frozen rigid, awake scene rebuilds packed contact and constraint
        # arenas during the next solve. Its persistent warm start is saved here.
        return {"schema": 1, "identity": _identity(env), "cycles": env.cycles,
                "wrapper_steps": wrapper.common_step_counter, "rng": env.rng.get_state(),
                "reset": env.reset_sampler.state_dict(), "observation": wrapper._observation.cpu().clone(),
                "fields": {name: value.cpu().clone() for name, value in _fields(wrapper).items()}}


@torch.no_grad()
def restore_physical_checkpoint(wrapper, payload):
    """Resume a new identical training simulator and return its policy observation."""
    env = wrapper.physical_env
    _require_online_warp(env)
    if payload["schema"] != 1 or payload["identity"] != _identity(env):
        raise ValueError("Online physical checkpoint differs from the configured simulator")
    if env.cycles or wrapper.common_step_counter:
        raise ValueError("Online physical checkpoint restore requires a fresh simulator")
    if payload["cycles"] != payload["wrapper_steps"]:
        raise ValueError("Online physical checkpoint has inconsistent control counters")
    if env.progress is None:
        env.reset(frames=0)
    _require_eligible(env)
    with env.batch.stream():
        targets = _fields(wrapper)
        saved = payload["fields"]
        if targets.keys() != saved.keys():
            raise ValueError("Online physical checkpoint uses a different Warp data layout")
        for name, target in targets.items():
            widened = name == "perception.state" and saved[name].shape[:-1] == target.shape[:-1]
            if (saved[name].shape != target.shape and not widened) or saved[name].dtype != target.dtype:
                raise ValueError(f"Invalid online checkpoint field {name}")
        for name, target in targets.items():
            value = saved[name]
            if name == "perception.state" and value.shape[-1] < target.shape[-1]:
                # Older sensing states lack the arm columns: those episodes run without the arm model.
                value = torch.cat((value, value.new_zeros((*value.shape[:-1], target.shape[-1] - value.shape[-1]))), -1)
            target.copy_(value)
        if env.domain is not None:
            env.batch.set_domain(env.domain.factors, **env.domain.hand())
        env._state = env.batch.state()
        observation = env._observation()
        if not torch.equal(observation, payload["observation"].to(env.device)):
            from ..mdp import START_HOLD

            # A warm start into a start hold changes the goal of worlds inside their first controls; only those differ.
            if not START_HOLD:
                raise RuntimeError("Restored physical observation differs from its checkpoint witness")
            held = (observation != payload["observation"].to(env.device)).any(-1)
            if bool((held & ~(env.progress.steps < START_HOLD)).any()):
                raise RuntimeError("Restored physical observation differs outside the start hold")
            print(f"start hold: {int(held.sum())} restored worlds inside the hold see the held goal", flush=True)
        env.rng.set_state(payload["rng"].cpu())
        env.reset_sampler.load_state_dict(payload["reset"])
        env.cycles = payload["cycles"]
        wrapper.common_step_counter = payload["wrapper_steps"]
        wrapper._observation = observation
        wrapper.transition = {}
    return observation
