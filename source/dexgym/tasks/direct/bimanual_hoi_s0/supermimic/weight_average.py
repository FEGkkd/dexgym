"""Running average of the actor weights (evaluation only; the training itself never uses it).

DEXGYM_ACTOR_AVERAGE=0.998 keeps an exponential average with that decay per actor update. The saved policies of one
run differ a lot from one save to the next although the training reward grows steadily; the average removes that noise.
"""
import os

import torch


class WeightAverage:
    def __init__(self, decay):
        if not 0.0 < decay < 1.0:
            raise ValueError("DEXGYM_ACTOR_AVERAGE must lie between 0 and 1")
        self.decay, self.updates, self.state = decay, 0, None

    @classmethod
    def from_environment(cls):
        value = os.environ.get("DEXGYM_ACTOR_AVERAGE")
        return cls(float(value)) if value else None

    @torch.no_grad()
    def update(self, module):
        current = module.state_dict()
        if self.state is None:
            self.state = {name: value.detach().clone() for name, value in current.items()}
        self.updates += 1
        # Early on the window is the whole history, so the starting weights do not linger.
        decay = min(self.decay, self.updates / (self.updates + 9.0))
        for name, value in current.items():
            if value.is_floating_point():
                self.state[name].lerp_(value.detach(), 1.0 - decay)
            else:
                self.state[name].copy_(value)
