"""Deterministic study gravity by physical replay clock, including after ring wrap."""
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class GravityRamp:
    prefill_controls: int
    controls_per_iteration: int
    iterations: int = 1500

    def __post_init__(self):
        if min(self.prefill_controls, self.controls_per_iteration) < 1 or self.iterations < 2:
            raise ValueError("A gravity ramp needs nonempty prefill and at least two training iterations")

    def scale(self, iteration):
        return min(max(iteration - 1, 0), self.iterations - 1) / (self.iterations - 1)

    def replay_z(self, chronological_ids, *, first_control, num_envs):
        controls = first_control + chronological_ids.div(num_envs, rounding_mode="floor")
        iteration_offset = (controls - self.prefill_controls).div(self.controls_per_iteration,
                                                                 rounding_mode="floor")
        fraction = iteration_offset.clamp(0, self.iterations - 1).to(torch.float64) / (self.iterations - 1)
        return (-9.81 * fraction).float()


def sampled_context(batch, context):
    if "sim" in batch:
        # Domain-randomized replay stores each transition's own context.
        return batch["sim"]
    sim = context[batch["env"]]
    if "gravity_z" not in batch:
        return sim
    z = batch["gravity_z"]
    if z.ndim == 2:
        sim = sim[:, None, :].expand(*z.shape, sim.shape[-1])
    return torch.cat((sim[..., :2], z.unsqueeze(-1), sim[..., 3:]), dim=-1)
