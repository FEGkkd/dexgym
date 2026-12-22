"""Random episode length during training (DEXGYM_EPISODE_CAP="200,500" control steps, default off).

An episode may start anywhere in the clip and otherwise runs until it fails or the clip ends, so every start adds
practice to the late phases and an early phase is practised only by the few episodes that start before it. A limited
length spreads the practice over the clip. Episodes that start at the first frame keep running to the end, and a
stopped episode counts as a timeout (its value is bootstrapped), not as a failure.
"""

from dataclasses import replace
import os

import torch

UNLIMITED = 1 << 30


class EpisodeCap:
    def __init__(self, shortest, longest, count, device):
        if not 0 < shortest <= longest:
            raise ValueError("DEXGYM_EPISODE_CAP needs 0 < shortest <= longest")
        self.bounds = shortest, longest
        self.steps = torch.full((count,), UNLIMITED, dtype=torch.long, device=device)

    @classmethod
    def from_environment(cls, count, device):
        text = os.environ.get("DEXGYM_EPISODE_CAP")
        return cls(*map(int, text.split(",")), count, device) if text else None

    def begin(self, mask, frames, generator):
        drawn = torch.randint(self.bounds[0], self.bounds[1] + 1, self.steps.shape, generator=generator,
                              device=self.steps.device)
        self.steps = torch.where(mask, torch.where(frames == 0, UNLIMITED, drawn), self.steps)

    def apply(self, transition):
        capped = (transition.progress.steps >= self.steps) & ~transition.terminated
        return replace(transition, truncated=transition.truncated | capped)
