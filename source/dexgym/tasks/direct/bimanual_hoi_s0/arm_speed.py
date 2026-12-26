"""Training-only cost on wrist commands that ask the robot's arm joints for more speed than they have (DEXGYM_ARM_SPEED).

The robot moves every arm joint at 48.6 deg/s at most (30 % velocity ratio). The training has free wrists with a lag and a cap on the
speed of the whole wrist only, so nothing there tells the policy that a joint is at its limit; on the robot one of them is for more than
a third of the time (2026-12-24). A table made with the real arm controller turns the issued wrist command into the joint speeds it asks
for: joint speeds per wrist twist at every reference frame, for one reference at one place in front of the robot
(artifacts/cube_new1/banks/arm_speed_new1_low.npz: new 1 at the installed place).

DEXGYM_ARM_SPEED="TABLE.npz,SOFT,WEIGHT": beyond SOFT x the speed cap each joint costs WEIGHT * x^2 / (1 + x), x = 1 at the cap. Off by
default. The simulator and the imagined rollouts use the same rule; the policy is not told anything new.
"""

import os
from math import isfinite

import numpy as np
import torch


class ArmSpeedCost:
    def __init__(self, table, soft, weight, wrist_reference):
        if not (0. < soft < 1. and isfinite(weight) and weight >= 0.):
            raise ValueError('DEXGYM_ARM_SPEED="TABLE.npz,SOFT,WEIGHT" needs 0 < SOFT < 1 and WEIGHT >= 0')
        with np.load(table) as z:
            speed, cap, wrists = z["speed_per_twist"], float(z["cap_rad_s"]), z["wrist_ref"]
        own = wrist_reference.detach().cpu().numpy()
        if speed.shape != (len(own), 2, 7, 6) or wrists.shape != own.shape or np.abs(wrists[..., :3] - own[..., :3]).max() > .01:
            raise ValueError(f"{table} was made for another reference")
        self.soft, self.weight = soft, weight
        # A device tensor made here once: the captured imagination graph must not create new ones.
        self.share_per_twist = torch.as_tensor(speed / cap, dtype=torch.float32, device=wrist_reference.device)

    def share(self, wrist_twist, frames):
        """Joint speeds, (worlds, 14), as a share of the cap, for the issued wrist twist (worlds, 2, 6) aimed at these reference frames."""
        return (self.share_per_twist[frames] @ wrist_twist[..., None]).flatten(1)

    def __call__(self, wrist_twist, frames):
        over = (self.share(wrist_twist, frames).abs() - self.soft).clamp_min(0.) / (1. - self.soft)
        return self.weight * (over.square() / (1. + over)).sum(-1)


def arm_speed_cost(wrist_reference):
    """The cost asked for by DEXGYM_ARM_SPEED, or None."""
    value = os.environ.get("DEXGYM_ARM_SPEED")
    if not value:
        return None
    table, soft, weight = value.rsplit(",", 2)
    return ArmSpeedCost(table, float(soft), float(weight), wrist_reference)
