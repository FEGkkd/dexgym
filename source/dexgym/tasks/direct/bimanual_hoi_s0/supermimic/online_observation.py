"""Online Cube1 actor layouts and migration of the surface-distance input columns."""

import torch

from dexgym.algorithms.supermimic.dex_reference.common import RunningNorm
from dexgym.algorithms.supermimic.dex_reference.networks import Actor

from ..mdp import ACTION_DIM, OBSERVATION_DIM, OBSERVATION_DIM_WITHOUT_SURFACE, without_surface_geometry


class OnlineActor(Actor):
    def __init__(self, observation_dim=OBSERVATION_DIM):
        if observation_dim not in (OBSERVATION_DIM, OBSERVATION_DIM_WITHOUT_SURFACE):
            raise ValueError(f"Unknown Cube1 actor observation width: {observation_dim}")
        super().__init__(observation_dim, ACTION_DIM)
        self.observation_dim = observation_dim
        self.norm = RunningNorm(observation_dim, max_count=float("inf"))

    def simulation_input(self, full_observation):
        if self.observation_dim == OBSERVATION_DIM_WITHOUT_SURFACE:
            return without_surface_geometry(full_observation)
        return full_observation

    def simulation_action(self, full_observation):
        return self(self.simulation_input(full_observation))

    @classmethod
    def from_state_dict(cls, state):
        actor = cls(state["net.0.weight"].shape[-1])
        actor.load_state_dict(state)
        return actor


def migrate_actor_state(state):
    """Copy the retained input columns, treating removed normalized inputs as zero."""
    return dict(state) | {
        name: without_surface_geometry(state[name])
        for name in ("net.0.weight", "norm.mean", "norm.var")
    }


def migrate_actor_optimizer(state):
    """Slice the AdamW moments of the first linear weight in parameter order."""
    first_weight = state["param_groups"][0]["params"][0]
    slots = state["state"].get(first_weight)
    if slots is None:
        return state
    retained = {
        key: without_surface_geometry(value) if isinstance(value, torch.Tensor) and value.ndim > 0 else value
        for key, value in slots.items()
    }
    return dict(state) | {"state": dict(state["state"]) | {first_weight: retained}}
